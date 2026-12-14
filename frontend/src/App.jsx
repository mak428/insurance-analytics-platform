import { useState } from "react";
import {
  ResponsiveContainer, LineChart, Line, BarChart, Bar, Cell, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
} from "recharts";

/* ---------- helpers ---------- */
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 160)}`);
  return res.json();
}
const money = (x) => (x >= 1e6 ? `${(x / 1e6).toFixed(2)}M` : x >= 1e3 ? `${(x / 1e3).toFixed(1)}k` : x.toFixed(0));
const num = (x, d = 3) => (Math.abs(x) < 0.001 && x !== 0 ? x.toExponential(1) : Number(x).toFixed(d));
const COLORS = { empirical: "var(--ink)", pareto: "var(--accent)", lognormal: "var(--c2)", weibull: "var(--c3)", gamma: "var(--c4)" };

function Panel({ question, title, term, sub, source, caveat, takeaway = () => "Review the chart and compare the results shown.", onRun, label = "Run", disabled = false, children }) {
  const [state, setState] = useState({ loading: false, error: null, data: null });
  const run = async () => {
    setState((s) => ({ ...s, loading: true, error: null }));
    try { setState({ loading: false, error: null, data: await onRun() }); }
    catch (e) { setState((s) => ({ ...s, loading: false, error: e.message })); }
  };
  return (
    <article className="analysis-panel">
      <header className="panel-heading">
        <h3>{question || title}</h3>
        <p className="term">{term || sub}</p>
        {source && <p className="source"><strong>Data:</strong> {source}</p>}
        {caveat && <p className="caveat">{caveat}</p>}
      </header>
      <div className="bar">
        <button onClick={run} disabled={state.loading || disabled}>{state.loading ? "Running…" : label}</button>
        {state.error && <span className="err">Request failed: {state.error}. Is the backend running on port 8000?</span>}
      </div>
      {disabled && !state.data && <p className="hint prerequisite">Run the severity fit first to choose the distribution for this comparison.</p>}
      {state.data ? (
        <div className="result-layout">
          <div className="result-content">{children(state.data)}</div>
          <aside className="takeaway"><strong>What this means</strong><p>{takeaway(state.data)}</p></aside>
        </div>
      ) : !disabled && !state.loading && <p className="hint">Run this analysis to see results.</p>}
    </article>
  );
}
const Chart = ({ children, h = 300 }) => <div style={{ height: h }}><ResponsiveContainer>{children}</ResponsiveContainer></div>;
const Stats = ({ items }) => (
  <div className="stats">{items.map(([k, v]) => <div key={k}><span>{k}</span><b>{v}</b></div>)}</div>
);

/* ---------- panels ---------- */
function Severity({ onBest }) {
  return (
    <Panel question="How large could a claim be?" term="Severity distributions · maximum-likelihood fit" source="liability_claims.csv · positive claim amounts"
      caveat="ClaimAmount is a policy-level total, not a per-claim amount. The data also excludes zero-claim policies."
      takeaway={(r) => `The highlighted ${r.fits[0].distribution} fit has the lowest AIC of the four. That makes it the best relative fit here, not a guarantee about future claims.`}
      label="Fit severity models"
      onRun={async () => { const r = await api("/api/severity/fit", { source: "liability" }); onBest(r.fits[0]); return r; }}>
      {(r) => {
        const t = r.tail_comparison;
        const rows = t.quantiles.map((q, i) => ({ q: `${q * 100}%`, empirical: t.empirical[i], ...Object.fromEntries(r.fits.map((f) => [f.distribution, t[f.distribution][i]])) }));
        return (<>
          <Chart>
            <LineChart data={rows}>
              <CartesianGrid stroke="var(--rule)" /><XAxis dataKey="q" /><YAxis tickFormatter={money} />
              <Tooltip formatter={money} /><Legend />
              {["empirical", ...r.fits.map((f) => f.distribution)].map((k) => <Line key={k} dataKey={k} stroke={COLORS[k]} strokeWidth={k === "empirical" ? 3 : 2} dot={false} />)}
            </LineChart>
          </Chart>
          <table><thead><tr><th>Family</th><th>AIC</th><th>BIC</th><th>KS statistic</th></tr></thead>
            <tbody>{r.fits.map((f, i) => <tr key={f.distribution} className={i === 0 ? "best" : ""}><td>{f.distribution}</td><td>{f.aic.toFixed(0)}</td><td>{f.bic.toFixed(0)}</td><td>{num(f.ks_statistic)}</td></tr>)}</tbody></table>
        </>);
      }}
    </Panel>
  );
}

function MonteCarlo() {
  return (
    <Panel question="What could total claims cost in a year?" term="Aggregate annual loss · Monte Carlo simulation" source="liability_claims.csv · claim frequency and severity"
      caveat="The source has no zero-claim policies, and ClaimAmount is a policy-level total used here as claim size. Treat this as a demonstration, not a pricing estimate."
      takeaway={(r) => `In these simulations, about 5% of years exceed the ${money(r.var_95)} VaR threshold. In those worst 5%, average loss is ${money(r.tvar_95)} (TVaR).`}
      label="Simulate 5,000 years"
      onRun={() => api("/api/monte-carlo/simulate", { n_trials: 5000 })}>
      {(r) => {
        const { counts, bin_edges: e } = r.histogram;
        const rows = counts.map((c, i) => ({ x: (e[i] + e[i + 1]) / 2, count: c, tail: e[i] >= r.var_95 }));
        return (<>
          <Stats items={[["Mean", money(r.mean)], ["VaR 95%", money(r.var_95)], ["TVaR 95%", money(r.tvar_95)], ["VaR 99%", money(r.var_99)], ["TVaR 99%", money(r.tvar_99)]]} />
          <Chart>
            <BarChart data={rows} barCategoryGap={0}>
              <CartesianGrid stroke="var(--rule)" vertical={false} /><XAxis dataKey="x" tickFormatter={money} minTickGap={40} /><YAxis />
              <Tooltip labelFormatter={money} />
              <Bar dataKey="count">{rows.map((d, i) => <Cell key={i} fill={d.tail ? "var(--tail)" : "var(--accent)"} />)}</Bar>
            </BarChart>
          </Chart>
        </>);
      }}
    </Panel>
  );
}

function Quadrature({ best }) {
  const fit = best;
  return (
    <Panel question="How do two methods estimate capped claim cost?" term={`Quadrature vs. Monte Carlo · ${fit ? `${fit.distribution} severity fit` : "requires severity fit"}`}
      source="liability_claims.csv · uses the selected severity fit"
      caveat="Compares calculation accuracy for a $10,000 claim cap; it is not a premium estimate."
      takeaway={(r) => {
        const qError = r.quadrature.abs_errors.at(-1);
        const mError = r.monte_carlo.abs_errors.at(-1);
        const better = qError <= mError ? "Quadrature" : "Monte Carlo";
        return `${better} has the smaller error at its largest tested setting. The reference value is the estimated average claim cost after applying the $10,000 cap.`;
      }}
      label="Run convergence study" disabled={!fit}
      onRun={() => api("/api/quadrature/convergence", { distribution: fit.distribution, params: fit.scipy_params, limit: 10000 })}>
      {(r) => {
        const q = r.quadrature.node_counts.map((n, i) => ({ n, err: Math.max(r.quadrature.abs_errors[i], 1e-14) }));
        const m = r.monte_carlo.sample_sizes.map((n, i) => ({ n, err: Math.max(r.monte_carlo.abs_errors[i], 1e-14) }));
        return (<>
          <Stats items={[["Reference value", r.reference_value.toFixed(2)]]} />
          <Chart>
            <LineChart>
              <CartesianGrid stroke="var(--rule)" />
              <XAxis dataKey="n" type="number" scale="log" domain={["auto", "auto"]} name="evaluations" />
              <YAxis scale="log" domain={[1e-14, "auto"]} allowDataOverflow tickFormatter={(v) => v.toExponential(0)} />
              <Tooltip /><Legend />
              <Line data={q} dataKey="err" name="Gauss–Legendre (nodes)" stroke="var(--accent)" strokeWidth={2} />
              <Line data={m} dataKey="err" name="Monte Carlo (samples)" stroke="var(--tail)" strokeWidth={2} />
            </LineChart>
          </Chart>
        </>);
      }}
    </Panel>
  );
}

function Credibility() {
  return (
    <Panel question="Does blending history with portfolio experience improve estimates?" term="Credibility · held-out period validation" source="Dataset_of_health_insurance_portfolio.xlsx"
      caveat="The bars show mean squared error (MSE), not dollars. Lower is better."
      takeaway={(r) => {
        const scores = [["Credibility blend", r.credibility_mse], ["Individual history", r.individual_only_mse], ["Portfolio average", r.portfolio_only_mse]];
        const [bestName] = scores.reduce((bestScore, score) => score[1] < bestScore[1] ? score : bestScore);
        return `${bestName} had the lowest mean squared error on the hidden latest periods. MSE is an error score, not a currency amount.`;
      }}
      label="Validate credibility"
      onRun={() => api("/api/credibility/validate", {})}>
      {(r) => {
        const rows = [["Credibility blend", r.credibility_mse], ["Individual only", r.individual_only_mse], ["Portfolio only", r.portfolio_only_mse]].map(([name, mse]) => ({ name, mse }));
        return (<>
          <Stats items={[["Insureds tested", r.n_holdout_entities.toLocaleString()]]} />
          <Chart h={220}>
            <BarChart data={rows} layout="vertical" margin={{ left: 30 }}>
              <CartesianGrid stroke="var(--rule)" horizontal={false} /><XAxis type="number" tickFormatter={(value) => Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 })} /><YAxis type="category" dataKey="name" width={130} />
              <Tooltip formatter={(value) => Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 })} />
              <Bar dataKey="mse" name="Mean squared error (MSE)">{rows.map((d, i) => <Cell key={i} fill={i === 0 ? "var(--accent)" : "var(--muted)"} />)}</Bar>
            </BarChart>
          </Chart>
        </>);
      }}
    </Panel>
  );
}

function TimeSeries() {
  return (
    <Panel question="How might monthly claim counts change?" term="Time-series forecast · Holt-Winters" source="data_synthetic.csv · 24 monthly points"
      caveat="There are no claim-event dates. Counts are grouped by policy renewal month, so this is a proxy, not actual monthly claim timing."
      takeaway={({ fc }) => `The chart extends the historical pattern six months ahead. The dashed upper and lower lines mark the 95% range; the backtest MAPE is ${fc.backtest_mape_pct == null ? "not available" : `${fc.backtest_mape_pct.toFixed(1)}%`}.`}
      label="Forecast 6 months"
      onRun={async () => ({ hist: await api("/api/timeseries/monthly"), fc: await api("/api/timeseries/forecast", { horizon: 6, holdout: 6 }) })}>
      {({ hist, fc }) => {
        const rows = hist.dates.map((d, i) => ({ d, actual: hist.values[i] }))
          .concat(fc.forecast_dates.map((d, i) => ({ d, forecast: fc.forecast_values[i], lo: fc.ci_lower_95[i], hi: fc.ci_upper_95[i] })));
        return (<>
          <Stats items={[["Backtest MAPE", fc.backtest_mape_pct == null ? "n/a" : `${fc.backtest_mape_pct.toFixed(1)}%`], ["Stationary (ADF, 5%)", hist.stationarity.is_stationary_at_5pct ? "yes" : "no"]]} />
          <Chart>
            <LineChart data={rows}>
              <CartesianGrid stroke="var(--rule)" /><XAxis dataKey="d" tickFormatter={(d) => d.slice(0, 7)} minTickGap={30} /><YAxis domain={["auto", "auto"]} />
              <Tooltip /><Legend />
              <Line dataKey="actual" stroke="var(--ink)" strokeWidth={2} dot={false} />
              <Line dataKey="forecast" stroke="var(--accent)" strokeWidth={2} dot />
              <Line dataKey="hi" name="95% upper" stroke="var(--accent)" strokeDasharray="4 4" dot={false} />
              <Line dataKey="lo" name="95% lower" stroke="var(--accent)" strokeDasharray="4 4" dot={false} />
            </LineChart>
          </Chart>
        </>);
      }}
    </Panel>
  );
}

function Ml() {
  return (
    <Panel question="Which model better predicts claim size?" term="Severity prediction · Gamma GLM vs. gradient boosting" source="insurance_dataset.csv · policy and demographic features"
      caveat="The models are evaluated on a held-out sample. Better ranking does not always mean smaller claim-size errors."
      takeaway={(r) => {
        const winner = r.gbm.gini >= r.glm_gamma.gini ? "Gradient boosting" : "Gamma GLM";
        return `${winner} ranks higher-loss policies better by Gini. Compare RMSE and MAE as well if your priority is the size of the prediction error.`;
      }}
      label="Train and evaluate"
      onRun={() => api("/api/ml/evaluate")}>
      {(r) => {
        const g = r.lorenz_curve_gbm, l = r.lorenz_curve_glm;
        const rows = g.cumulative_share_of_policies.map((x, i) => ({ x, gbm: g.cumulative_share_of_losses[i], glm: l.cumulative_share_of_losses[i], even: x }));
        return (<>
          <Chart h={260}>
            <LineChart data={rows}>
              <CartesianGrid stroke="var(--rule)" /><XAxis dataKey="x" type="number" domain={[0, 1]} /><YAxis domain={[0, 1]} />
              <Tooltip formatter={(v) => v.toFixed(3)} /><Legend />
              <Line dataKey="even" name="No skill" stroke="var(--muted)" strokeDasharray="4 4" dot={false} />
              <Line dataKey="gbm" name="Gradient boosting" stroke="var(--accent)" strokeWidth={2} dot={false} />
              <Line dataKey="glm" name="Gamma GLM" stroke="var(--c2)" strokeWidth={2} dot={false} />
            </LineChart>
          </Chart>
          <table><thead><tr><th>Model</th><th>Gini</th><th>RMSE</th><th>MAE</th></tr></thead>
            <tbody>{[["Gamma GLM", r.glm_gamma], ["Gradient boosting", r.gbm]].map(([n, m]) => <tr key={n}><td>{n}</td><td>{m.gini.toFixed(3)}</td><td>{m.rmse.toFixed(0)}</td><td>{m.mae.toFixed(0)}</td></tr>)}</tbody></table>
        </>);
      }}
    </Panel>
  );
}

export default function App() {
  const [best, setBest] = useState(null);
  return (
    <>
      <header>
        <h1>Risk Theory Workbench</h1>
        <p>Explore claim sizes, estimate annual portfolio risk, then compare forecasting and prediction methods. Each analysis names its data and explains the result.</p>
      </header>
      <main>
        <section className="flow-section">
          <div className="flow-heading"><span>01</span><div><h2>Claim size</h2><p>Start by fitting a model to the size of individual claims.</p></div></div>
          <Severity onBest={setBest} />
        </section>
        <section className="flow-section">
          <div className="flow-heading"><span>02</span><div><h2>Total yearly risk</h2><p>Use claim frequency and claim size to explore annual losses.</p></div></div>
          <MonteCarlo />
        </section>
        <section className="flow-section">
          <div className="flow-heading"><span>03</span><div><h2>Other analyses</h2><p>Compare estimation, credibility, forecasting, and prediction approaches.</p></div></div>
          <div className="analysis-grid">
            <Quadrature best={best} />
            <Credibility />
            <TimeSeries />
            <Ml />
          </div>
        </section>
        <details className="glossary">
          <summary>Glossary</summary>
          <dl>
            <div><dt>VaR</dt><dd>A loss threshold. 95% VaR is exceeded in about 5% of simulated years.</dd></div>
            <div><dt>TVaR</dt><dd>The average loss among outcomes beyond the VaR threshold.</dd></div>
            <div><dt>AIC</dt><dd>A score for comparing model fit while accounting for complexity; lower is better.</dd></div>
            <div><dt>Gini</dt><dd>A score for how well a model ranks higher-loss policies; higher is better.</dd></div>
          </dl>
        </details>
      </main>
    </>
  );
}
