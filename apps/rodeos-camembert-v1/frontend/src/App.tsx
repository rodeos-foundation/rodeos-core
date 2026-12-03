
import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Boxes,
  Bot,
  ChevronRight,
  ClipboardList,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  LockKeyhole,
  Microscope,
  Network,
  Plus,
  RefreshCw,
  Settings,
  ShieldCheck,
  ShieldAlert,
} from 'lucide-react';
import AgentsPage from './AgentsPage';
import './agents-workspace.css';

type Finding = {
  id: string;
  severity: string;
  status: string;
  title: string;
  detail: string;
  recommendation: string;
};

type Security = {
  overall: string;
  startup_allowed: boolean;
  checked_at: string;
  findings: Finding[];
};

type RecordItem = {
  id: number;
  name: string;
  category: string;
  biological_space: string;
  description: string;
  created_at: string;
};

const API =
  (import.meta as any).env?.VITE_RODEOS_API_URL ||
  'http://127.0.0.1:8001';

const spaces = [
  ['preclinical_real', 'Preclinical Real', 'Live experimental data'],
  ['preclinical_simulated', 'Preclinical Simulated', 'Unreal Engine environment'],
  ['clinical_real', 'Clinical Real', 'Clinical evidence'],
  ['clinical_simulated', 'Clinical Simulated', 'Clinical scenario models'],
];

const modules = [
  ['Overview', LayoutDashboard],
  ['Coordinators', Network],
  ['Assays', FlaskConical],
  ['Observations', Microscope],
  ['Arguments', ClipboardList],
  ['Flows', GitBranch],
  ['Simulation', Boxes],
  ['Agents', Bot],
] as const;

function App() {
  const [security, setSecurity] = useState<Security | null>(null);
  const [system, setSystem] = useState<any>(null);
  const [records, setRecords] = useState<RecordItem[]>([]);
  const [error, setError] = useState('');
  const [active, setActive] = useState('Overview');
  const [loading, setLoading] = useState(true);
  const [showAdd, setShowAdd] = useState(false);

  async function load() {
    setLoading(true);
    setError('');

    try {
      const [s, sys, r] = await Promise.all([
        fetch(`${API}/api/v1/security/status`),
        fetch(`${API}/api/v1/system`),
        fetch(`${API}/api/v1/records`),
      ]);

      if (!s.ok || !sys.ok || !r.ok) {
        throw new Error('Backend returned an error.');
      }

      setSecurity(await s.json());
      setSystem(await sys.json());
      setRecords(await r.json());
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : 'Cannot connect to RodeOS backend.'
      );
      setSecurity(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
    const timer = setInterval(load, 30000);
    return () => clearInterval(timer);
  }, []);

  const counts = useMemo(
    () => ({
      assays: records.filter(x => x.category === 'assay').length,
      observations: records.filter(x => x.category === 'observation').length,
      arguments: records.filter(x => x.category === 'argument').length,
      flows: records.filter(x => x.category === 'flow').length,
    }),
    [records]
  );

  const status = security?.overall || 'unknown';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <img
            src="/rodeos-camembert-logo.png"
            alt="RodeOS Camembert"
            className="brand-logo"
          />
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <nav>
          {modules.map(([label, Icon]) => (
            <button
              key={label}
              className={`nav-item ${active === label ? 'active' : ''}`}
              onClick={() => setActive(label)}
            >
              <Icon size={17} />
              <span>{label}</span>
              {label === 'Overview' && <span className="nav-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="local-pill">
            <span /> LOCAL INSTANCE
          </div>

          <button className="nav-item">
            <Settings size={17} />
            Settings
          </button>

          <div className="user-chip">
            <div className="avatar">R</div>
            <div>
              <b>Research Workspace</b>
              <small>Local environment</small>
            </div>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="crumb">
            RodeOS <ChevronRight size={14} /> <b>{active}</b>
          </div>

          <div className="top-actions">
            <span className="local-label">
              <LockKeyhole size={13} /> On-premises / Local
            </span>

            <button
              className="icon-btn"
              onClick={load}
              title="Refresh"
            >
              <RefreshCw size={16} />
            </button>
          </div>
        </header>

        <div className="content">
          <div className="page-heading">
            <div>
              <div className="eyebrow">
                PRECLINICAL RESEARCH OPERATING SYSTEM
              </div>

              <h1>
                {active === 'Overview'
                  ? 'Research overview'
                  : active === 'Agents'
                    ? 'Agent management'
                    : active}
              </h1>

              <p>
                {active === 'Overview'
                  ? 'A unified workspace for experiments, evidence, simulation and decisions.'
                  : active === 'Agents'
                    ? 'Manage local and hosted agents, models and calibration workflows.'
                    : 'RodeOS operational workspace'}
              </p>
            </div>

            {active !== 'Agents' && (
              <button
                className="primary-btn"
                onClick={() => setShowAdd(true)}
              >
                <Plus size={16} /> New record
              </button>
            )}
          </div>

          {active === 'Agents' ? (
            <AgentsPage api={API} />
          ) : (
            <>
              {error && (
                <div className="error-banner">
                  <AlertTriangle size={18} />
                  <div>
                    <b>Backend connection unavailable</b>
                    <p>
                      {error} Start the Python backend at 127.0.0.1:8001.
                    </p>
                  </div>
                  <button onClick={load}>Retry</button>
                </div>
              )}

              <section className={`security-panel ${status}`}>
                <div className="security-icon">
                  {status === 'pass' ? (
                    <ShieldCheck />
                  ) : status === 'blocked' ? (
                    <ShieldAlert />
                  ) : (
                    <AlertTriangle />
                  )}
                </div>

                <div className="security-copy">
                  <div className="security-title">
                    Startup Security Check
                    <span className={`status-chip ${status}`}>
                      {loading ? 'CHECKING' : status.toUpperCase()}
                    </span>
                  </div>

                  <p>
                    {security
                      ? `Last checked ${new Date(
                          security.checked_at
                        ).toLocaleString()} · ${security.findings.length} checks reported`
                      : 'Security status has not been retrieved. The dashboard will not assume the system is secure.'}
                  </p>
                </div>

                <button className="subtle-btn" onClick={load}>
                  <RefreshCw size={14} /> Recheck
                </button>
              </section>

              {security && (
                <section className="findings-grid">
                  {security.findings.map(f => (
                    <div className="finding" key={f.id}>
                      <div className="finding-top">
                        <span className={`finding-dot ${f.status}`} />
                        <span>{f.id}</span>
                        <span className={`severity ${f.severity}`}>
                          {f.severity}
                        </span>
                      </div>

                      <b>{f.title}</b>
                      <p>{f.detail}</p>

                      {f.status !== 'pass' && (
                        <small>{f.recommendation}</small>
                      )}
                    </div>
                  ))}
                </section>
              )}

              <div className="section-head">
                <div>
                  <h2>Operational modules</h2>
                  <p>Core objects and orchestration layers.</p>
                </div>
              </div>

              <div className="metrics-grid">
                {[
                  ['Assays', counts.assays, FlaskConical],
                  ['Observations', counts.observations, Microscope],
                  ['Arguments', counts.arguments, ClipboardList],
                  ['Flows', counts.flows, GitBranch],
                ].map(([label, value, Icon]: any) => (
                  <div className="metric-card" key={label}>
                    <div className="metric-icon">
                      <Icon size={18} />
                    </div>
                    <span>{label}</span>
                    <strong>{value}</strong>
                    <small>Stored records</small>
                  </div>
                ))}
              </div>

              <div className="section-head">
                <div>
                  <h2>Recent records</h2>
                  <p>
                    Latest items saved in the local RodeOS database.
                  </p>
                </div>
              </div>

              <div className="table-card">
                <table>
                  <thead>
                    <tr>
                      <th>Name</th>
                      <th>Type</th>
                      <th>Biological space</th>
                      <th>Created</th>
                    </tr>
                  </thead>

                  <tbody>
                    {records.length ? (
                      records.slice(0, 8).map(r => (
                        <tr key={r.id}>
                          <td>
                            <b>{r.name}</b>
                            <small>{r.description}</small>
                          </td>
                          <td>
                            <span className="type-tag">
                              {r.category}
                            </span>
                          </td>
                          <td>
                            {r.biological_space.replace(/_/g, ' ')}
                          </td>
                          <td>
                            {new Date(r.created_at).toLocaleDateString()}
                          </td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td colSpan={4} className="empty">
                          {loading
                            ? 'Loading records…'
                            : 'No records yet. Create your first assay, observation, argument or flow.'}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="bottom-grid">
                <div className="info-card">
                  <div className="info-icon">
                    <Boxes />
                  </div>

                  <div>
                    <h3>Unreal simulation bridge</h3>
                    <p>
                      {system?.unreal?.message ||
                        'Simulation bridge status is not available.'}
                    </p>
                    <span className="muted-tag">
                      {system?.unreal?.connection || 'STATUS UNKNOWN'}
                    </span>
                  </div>
                </div>
              </div>

              <footer>
                RODEOS CAMEMBERT V1
                <span>
                  Local-first · Research data remains in your environment
                </span>
              </footer>
            </>
          )}
        </div>
      </main>

      {showAdd && (
        <AddRecord
          onClose={() => setShowAdd(false)}
          onSaved={() => {
            setShowAdd(false);
            load();
          }}
        />
      )}
    </div>
  );
}

function AddRecord({
  onClose,
  onSaved,
}: {
  onClose: () => void;
  onSaved: () => void;
}) {
  const [name, setName] = useState('');
  const [category, setCategory] = useState('assay');
  const [space, setSpace] = useState('preclinical_real');
  const [description, setDescription] = useState('');
  const [key, setKey] = useState('');
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr('');

    try {
      const r = await fetch(`${API}/api/v1/records`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-API-Key': key,
        },
        body: JSON.stringify({
          name,
          category,
          biological_space: space,
          description,
          payload: {},
        }),
      });

      if (!r.ok) {
        const data = await r.json();
        throw new Error(data.detail || 'Save failed');
      }

      onSaved();
    } catch (x) {
      setErr(
        x instanceof Error ? x.message : 'Save failed'
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      className="modal-backdrop"
      onMouseDown={e => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <form className="modal" onSubmit={save}>
        <div className="modal-head">
          <div>
            <div className="eyebrow">WORKSPACE RECORD</div>
            <h2>Create a record</h2>
          </div>

          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <label>
          Name
          <input
            required
            maxLength={160}
            value={name}
            onChange={e => setName(e.target.value)}
            placeholder="e.g. Rotarod motor assessment"
          />
        </label>

        <label>
          Record type
          <select
            value={category}
            onChange={e => setCategory(e.target.value)}
          >
            <option value="assay">Assay</option>
            <option value="observation">Observation</option>
            <option value="argument">Argument</option>
            <option value="flow">Flow</option>
          </select>
        </label>

        <label>
          Biological space
          <select
            value={space}
            onChange={e => setSpace(e.target.value)}
          >
            {spaces.map(([id, n]) => (
              <option key={id} value={id}>
                {n}
              </option>
            ))}
          </select>
        </label>

        <label>
          Description
          <textarea
            rows={3}
            value={description}
            onChange={e => setDescription(e.target.value)}
            maxLength={5000}
          />
        </label>

        <label>
          Backend API key
          <input
            type="password"
            value={key}
            onChange={e => setKey(e.target.value)}
            placeholder="Entered for this save only"
            autoComplete="off"
          />
          <small>
            Sent only to the local backend for this request.
            It is not saved in browser storage.
          </small>
        </label>

        {err && <div className="form-error">{err}</div>}

        <div className="modal-actions">
          <button
            type="button"
            className="subtle-btn"
            onClick={onClose}
          >
            Cancel
          </button>

          <button className="primary-btn" disabled={busy}>
            {busy ? 'Saving…' : 'Save record'}
          </button>
        </div>
      </form>
    </div>
  );
}

export default App;
