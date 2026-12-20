const BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
async function req(path, opts) {
  const r = await fetch(BASE + path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = Array.isArray(j.detail) ? j.detail.map(d => `${d.loc.slice(-1)}: ${d.msg}`).join("; ") : j.detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}
export const predict = a => req("/predict", { method: "POST", body: JSON.stringify(a) });
export const history = () => req("/predictions?limit=20");
export const stats = () => req("/stats");
export const modelInfo = () => req("/model-info");
