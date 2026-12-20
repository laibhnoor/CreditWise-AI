import { useEffect, useState, useCallback } from "react";
import { predict, history, stats, modelInfo } from "./api.js";

const months = [1, 2, 3, 4, 5, 6];
const SAMPLE = {
  LIMIT_BAL: 50000, SEX: 2, EDUCATION: 2, MARRIAGE: 1, AGE: 35,
  ...Object.fromEntries(months.map(i => [`PAY_${i}`, 0])),
  ...Object.fromEntries(months.map(i => [`BILL_AMT${i}`, 20000])),
  ...Object.fromEntries(months.map(i => [`PAY_AMT${i}`, 1500])),
};
const BAND_COLOR = { Low: "#2e9e5b", Medium: "#e0a100", High: "#d6453d" };
const pct = p => (p * 100).toFixed(1) + "%";

function Field({ label, name, form, set, children }) {
  return (
    <label className="field"><span>{label}</span>
      {children || <input type="number" value={form[name]} onChange={e => set(name, e.target.value)} required />}
    </label>
  );
}

function Select({ name, form, set, options }) {
  return (
    <select value={form[name]} onChange={e => set(name, e.target.value)}>
      {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
    </select>
  );
}

function Result({ r }) {
  const max = Math.max(...r.top_factors.map(f => Math.abs(f.contribution)), 1e-9);
  return (
    <section className="card">
      <h2>Result</h2>
      <div className="big" style={{ color: BAND_COLOR[r.risk_band] }}>
        {pct(r.probability_of_default)} <small>probability of default</small>
      </div>
      <p><span className="badge" style={{ background: BAND_COLOR[r.risk_band] }}>{r.risk_band} risk</span>{" "}
        {r.flagged ? "Flagged for review" : "Not flagged"} (threshold {pct(r.decision_threshold)})</p>
      {r.top_factors.length > 0 ? (
        <>
          <h3>Top factors</h3>
          {r.top_factors.map(f => (
            <div className="factor" key={f.feature}>
              <div className="flabel">{f.label}{f.value !== null && <em> = {typeof f.value === "number" ? +f.value.toFixed(2) : f.value}</em>}</div>
              <div className="bar">
                <div style={{ width: `${(Math.abs(f.contribution) / max) * 100}%`, background: f.contribution > 0 ? "#d6453d" : "#2e9e5b" }} />
              </div>
              <div className="fdir">{f.direction}</div>
            </div>
          ))}
        </>
      ) : <p className="muted">No explanation available (SHAP background data missing on the server).</p>}
      <p className="muted">Model: {r.model_name}</p>
    </section>
  );
}

export default function App() {
  const [form, setForm] = useState(SAMPLE);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [rows, setRows] = useState([]);
  const [st, setSt] = useState(null);
  const [info, setInfo] = useState(null);

  const refresh = useCallback(async () => {
    try { const [h, s] = await Promise.all([history(), stats()]); setRows(h.items); setSt(s); }
    catch (e) { setError("Cannot reach the API: " + e.message); }
  }, []);
  useEffect(() => { refresh(); modelInfo().then(setInfo).catch(() => {}); }, [refresh]);

  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  async function submit(e) {
    e.preventDefault(); setBusy(true); setError("");
    try {
      const payload = Object.fromEntries(Object.entries(form).map(([k, v]) => [k, Number(v)]));
      setResult(await predict(payload)); refresh();
    } catch (err) { setError(err.message); } finally { setBusy(false); }
  }

  return (
    <div className="page">
      <header><h1>CreditWise AI</h1><p>Probability of default, risk band and explanation for a credit applicant.</p></header>
      {error && <div className="error">{error}</div>}

      {st && (
        <div className="stats">
          <div><b>{st.total}</b><span>assessments</span></div>
          {["Low", "Medium", "High"].map(b => <div key={b}><b style={{ color: BAND_COLOR[b] }}>{st.by_band[b]}</b><span>{b}</span></div>)}
          <div><b>{st.avg_probability == null ? "–" : pct(st.avg_probability)}</b><span>avg PD</span></div>
        </div>
      )}

      <div className="grid">
        <form className="card" onSubmit={submit}>
          <h2>Applicant</h2>
          <div className="row">
            <Field label="Credit limit" name="LIMIT_BAL" form={form} set={set} />
            <Field label="Age" name="AGE" form={form} set={set} />
          </div>
          <div className="row">
            <Field label="Sex"><Select name="SEX" form={form} set={set} options={[[1, "Male"], [2, "Female"]]} /></Field>
            <Field label="Education"><Select name="EDUCATION" form={form} set={set} options={[[1, "Graduate school"], [2, "University"], [3, "High school"], [4, "Other"]]} /></Field>
            <Field label="Marital status"><Select name="MARRIAGE" form={form} set={set} options={[[1, "Married"], [2, "Single"], [3, "Other"]]} /></Field>
          </div>
          <h3>Repayment status <small>(-2 none, -1 paid in full, 0 revolving, 1-9 months late)</small></h3>
          <div className="row six">{months.map(i => <Field key={i} label={`${i} mo ago`} name={`PAY_${i}`} form={form} set={set} />)}</div>
          <h3>Bill amounts</h3>
          <div className="row six">{months.map(i => <Field key={i} label={`${i} mo ago`} name={`BILL_AMT${i}`} form={form} set={set} />)}</div>
          <h3>Payments made</h3>
          <div className="row six">{months.map(i => <Field key={i} label={`${i} mo ago`} name={`PAY_AMT${i}`} form={form} set={set} />)}</div>
          <button disabled={busy}>{busy ? "Scoring…" : "Assess risk"}</button>
        </form>
        <div>
          {result ? <Result r={result} /> : <section className="card"><h2>Result</h2><p className="muted">Submit an applicant to see the assessment.</p></section>}
          {info && (
            <section className="card">
              <h2>Model</h2>
              <p>{info.model_name} · test PR-AUC {info.test_metrics.pr_auc.toFixed(3)} · ROC-AUC {info.test_metrics.roc_auc.toFixed(3)}</p>
              <p className="muted">Recall {pct(info.test_metrics.recall)}, precision {pct(info.test_metrics.precision)} at the chosen threshold. Fairness audit found group gaps (EDUCATION, MARRIAGE, AGE): treat scores as decision support, not automatic decisions.</p>
            </section>
          )}
        </div>
      </div>

      <section className="card">
        <h2>Recent assessments</h2>
        <table>
          <thead><tr><th>#</th><th>Time</th><th>Limit</th><th>Age</th><th>PD</th><th>Band</th></tr></thead>
          <tbody>
            {rows.map(r => (
              <tr key={r.id}>
                <td>{r.id}</td><td>{new Date(r.created_at).toLocaleString()}</td>
                <td>{r.applicant.LIMIT_BAL.toLocaleString()}</td><td>{r.applicant.AGE}</td>
                <td>{pct(r.probability_of_default)}</td>
                <td><span className="badge" style={{ background: BAND_COLOR[r.risk_band] }}>{r.risk_band}</span></td>
              </tr>
            ))}
            {rows.length === 0 && <tr><td colSpan="6" className="muted">No assessments yet.</td></tr>}
          </tbody>
        </table>
      </section>
    </div>
  );
}
