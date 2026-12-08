
import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity, AlertCircle, ArrowUpRight, Bot, BrainCircuit, CheckCircle2,
  Clock3, Cloud, Cpu, Dna, FileArchive, Image as ImageIcon, Play,
  RefreshCw, ShieldCheck, Upload, Workflow, Send, Radio,
} from 'lucide-react';

type Agent = {
  id: string;
  name: string;
  kind: string;
  runtime: string;
  status: string;
  description: string;
  capabilities: string[];
};

type ReferencePackage = {
  id: string;
  name: string;
  description: string;
  keypoint_count: number;
  views: Record<string, string>;
  created_at: string;
};

type CalibrationRun = {
  id: string;
  reference_package_id: string;
  status: string;
  runtime: string;
  config: Record<string, number | null>;
  result: Record<string, unknown>;
  message: string;
  created_at: string;
  updated_at: string;
};

const VIEWS = ['top', 'front', 'back', 'left', 'right'] as const;

const viewNames: Record<string, string> = {
  top: 'Top',
  front: 'Front',
  back: 'Back',
  left: 'Left',
  right: 'Right',
  side: 'Side (legacy)',
};

export default function AgentsPage({ api }: { api: string }) {
  // Use the existing Camembert backend for Unreal message forwarding.
  const UNREAL_API = api;

  const [agents, setAgents] = useState<Agent[]>([]);
  const [packages, setPackages] = useState<ReferencePackage[]>([]);
  const [runs, setRuns] = useState<CalibrationRun[]>([]);
  const [runtime, setRuntime] = useState<any>(null);
  const [apiKey, setApiKey] = useState('');
  const [selectedPackage, setSelectedPackage] = useState('');
  const [population, setPopulation] = useState(40);
  const [generations, setGenerations] = useState(100);
  const [mutation, setMutation] = useState(0.12);
  const [crossover, setCrossover] = useState(0.75);
  const [uploading, setUploading] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(true);

  // Unreal message state
  const [unrealMessage, setUnrealMessage] = useState(
    'RODEOS: Calibration agent ready'
  );
  const [unrealSending, setUnrealSending] = useState(false);
  const [unrealResult, setUnrealResult] = useState('');
  const [unrealError, setUnrealError] = useState('');
  const [unrealClients, setUnrealClients] = useState<number | null>(null);

  const load = useCallback(async () => {
    setBusy(true);
    setError('');

    try {
      const [a, p, r, rt] = await Promise.all([
        fetch(`${api}/api/v1/agents`),
        fetch(`${api}/api/v1/calibration/reference-packages`),
        fetch(`${api}/api/v1/calibration/runs`),
        fetch(`${api}/api/v1/calibration/runtime`),
      ]);

      for (const response of [a, p, r, rt]) {
        if (!response.ok) {
          throw new Error(`Backend request failed (${response.status}).`);
        }
      }

      const [agentData, packageData, runData, runtimeData] =
        await Promise.all([a.json(), p.json(), r.json(), rt.json()]);

      setAgents(agentData);
      setPackages(packageData);
      setRuns(runData);
      setRuntime(runtimeData);

      if (!selectedPackage && packageData.length) {
        setSelectedPackage(packageData[0].id);
      }
    } catch (e) {
      setError(
        e instanceof Error ? e.message : 'Could not load agent workspace.'
      );
    } finally {
      setBusy(false);
    }
  }, [api, selectedPackage]);

  useEffect(() => {
    void load();
  }, [load]);

  const calibrationAgent = agents.find(
    a => a.id === 'amber_reference_calibration'
  );

  const selected = packages.find(p => p.id === selectedPackage);
  const latestRun = runs[0];

  const completedRuns = useMemo(
    () => runs.filter(r => r.status === 'completed').length,
    [runs]
  );

  const selectedViews = selected
    ? [
        ...VIEWS.filter(view => Boolean(selected.views[view])),
        ...(selected.views.side ? ['side'] : []),
      ]
    : [];

  // Send a message through FastAPI to connected Unreal WebSocket clients.
  async function sendMessageToUnreal() {
    if (!unrealMessage.trim()) {
      setUnrealError('Enter a message before sending.');
      setUnrealResult('');
      return;
    }

    if (!apiKey.trim()) {
      setUnrealError(
        'Enter the local backend API key before sending to Unreal.'
      );
      setUnrealResult('');
      return;
    }

    setUnrealSending(true);
    setUnrealError('');
    setUnrealResult('');
    setUnrealClients(null);

    try {
      const response = await fetch(
        `${UNREAL_API}/api/v1/unreal/send`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-API-Key': apiKey.trim(),
          },
          body: JSON.stringify({
            command: 'LOG_MESSAGE',
            message: unrealMessage.trim(),
          }),
        }
      );

      const responseText = await response.text();

      let data: any = {};

      try {
        data = responseText ? JSON.parse(responseText) : {};
      } catch {
        data = {
          detail: responseText || `HTTP ${response.status}`,
        };
      }

      if (!response.ok) {
        throw new Error(
          data.detail || `Unreal request failed (${response.status}).`
        );
      }

      const notified = Number(data.clients_notified);

      setUnrealClients(
        Number.isFinite(notified) ? notified : null
      );

      setUnrealResult(
        notified > 0
          ? `Message sent successfully. ${notified} Unreal client(s) notified.`
          : 'Request accepted, but no connected Unreal clients were notified.'
      );
    } catch (e) {
      setUnrealError(
        e instanceof Error
          ? e.message
          : 'Could not send message to Unreal.'
      );
    } finally {
      setUnrealSending(false);
    }
  }

  async function uploadPackage(file?: File) {
    if (!file) {
      setError('No ZIP file was selected.');
      return;
    }

    if (!apiKey.trim()) {
      setError('Enter the local backend API key before uploading.');
      setNotice('');
      return;
    }

    if (!file.name.toLowerCase().endsWith('.zip')) {
      setError('Please select a ZIP file.');
      setNotice('');
      return;
    }

    setUploading(true);
    setError('');
    setNotice(`Uploading ${file.name}...`);

    try {
      const response = await fetch(
        `${api}/api/v1/calibration/reference-packages/upload?filename=${encodeURIComponent(file.name)}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/zip',
            'X-API-Key': apiKey.trim(),
          },
          body: file,
        }
      );

      const responseText = await response.text();
      let data: any = {};

      try {
        data = responseText ? JSON.parse(responseText) : {};
      } catch {
        data = {
          detail: responseText || `HTTP ${response.status}`,
        };
      }

      if (!response.ok) {
        throw new Error(
          data.detail || `Reference package upload failed (${response.status}).`
        );
      }

      setNotice(
        `Reference package "${data.name}" imported successfully.`
      );
      setSelectedPackage(data.id);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed.');
      setNotice('');
    } finally {
      setUploading(false);
    }
  }

  async function startCalibration() {
    if (!selectedPackage) {
      setError('Import or select a reference package first.');
      return;
    }

    if (!apiKey.trim()) {
      setError(
        'Enter the local backend API key before creating a calibration run.'
      );
      return;
    }

    setStarting(true);
    setError('');
    setNotice('');

    try {
      const response = await fetch(
        `${api}/api/v1/calibration/runs`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-API-Key': apiKey.trim(),
          },
          body: JSON.stringify({
            reference_package_id: selectedPackage,
            population_size: population,
            generations,
            mutation_rate: mutation,
            crossover_rate: crossover,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Could not create calibration run.');
      }

      setNotice(
        `Calibration run ${data.id.slice(0, 8)} created. It is waiting for a connected local worker.`
      );

      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not create run.');
    } finally {
      setStarting(false);
    }
  }

  return (
    <div className="agents-workspace">
      <div className="agents-intro">
        <div>
          <div className="eyebrow">HYBRID AGENT RUNTIME</div>
          <h2>Agent management</h2>
          <p>
            Manage client-local and RodeOS-hosted capabilities from one workspace.
          </p>
        </div>

        <button className="subtle-btn" onClick={() => void load()}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && (
        <div className="agent-alert error">
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div className="agent-alert success">
          <CheckCircle2 size={16} />
          <span>{notice}</span>
        </div>
      )}

      {/* Unreal message test panel */}
      <section className="agent-panel unreal-panel">
        <div className="agent-panel-heading">
          <div>
            <h3>Unreal Engine Connection</h3>
            <p>Send a test message to connected Unreal clients.</p>
          </div>
          <Radio size={20} />
        </div>

        <div className="agent-field">
          <label htmlFor="unreal-message">
            Message to Unreal
          </label>

          <input
            id="unreal-message"
            type="text"
            value={unrealMessage}
            onChange={e => setUnrealMessage(e.target.value)}
            placeholder="Enter your message..."
            maxLength={1000}
          />
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <button
            className="primary-btn"
            disabled={unrealSending || !unrealMessage.trim()}
            onClick={() => void sendMessageToUnreal()}
          >
            <Send size={14} />
            {unrealSending ? 'Sending...' : 'Send to Unreal'}
          </button>

          <small style={{ color: 'var(--text-muted, #888)' }}>
            POST {UNREAL_API}/api/v1/unreal/send
          </small>
        </div>

        {unrealError && (
          <div className="agent-alert error" style={{ marginTop: 14 }}>
            <AlertCircle size={16} />
            <span>{unrealError}</span>
          </div>
        )}

        {unrealResult && (
          <div className={`agent-alert ${unrealClients && unrealClients > 0 ? 'success' : 'error'}`} style={{ marginTop: 14 }}>
            {unrealClients && unrealClients > 0
              ? <CheckCircle2 size={16} />
              : <AlertCircle size={16} />}
            <span>{unrealResult}</span>
          </div>
        )}
      </section>

      <div className="agent-summary-grid">
        <div className="agent-summary-card">
          <Bot />
          <span>Registered agents</span>
          <strong>{agents.length}</strong>
          <small>Local and hybrid capabilities</small>
        </div>

        <div className="agent-summary-card">
          <FileArchive />
          <span>Reference packages</span>
          <strong>{packages.length}</strong>
          <small>Versioned calibration targets</small>
        </div>

        <div className="agent-summary-card">
          <Activity />
          <span>Calibration runs</span>
          <strong>{runs.length}</strong>
          <small>{completedRuns} completed</small>
        </div>

        <div className="agent-summary-card">
          <Cpu />
          <span>Local runtime</span>
          <strong>{runtime?.ready ? 'Ready' : 'Pending'}</strong>
          <small>{runtime?.connection || 'Checking connection'}</small>
        </div>
      </div>

      <div className="section-head">
        <div>
          <h2>Agent registry</h2>
          <p>Each agent declares its capability and execution location.</p>
        </div>
      </div>

      <div className="agent-registry-grid">
        {agents.map(agent => (
          <article className="agent-card" key={agent.id}>
            <div className="agent-card-top">
              <div className="agent-symbol">
                {agent.kind === 'vision_model'
                  ? <BrainCircuit />
                  : agent.kind === 'coordinator'
                    ? <Workflow />
                    : <Dna />}
              </div>

              <span className={`agent-status ${agent.status}`}>
                {agent.status.replace(/_/g, ' ')}
              </span>
            </div>

            <h3>{agent.name}</h3>
            <p>{agent.description}</p>

            <div className="agent-card-foot">
              <span>
                {agent.runtime === 'client_local'
                  ? <Cpu size={12} />
                  : agent.runtime === 'hybrid'
                    ? <Workflow size={12} />
                    : <Cloud size={12} />}
                {agent.runtime.replace(/_/g, ' ')}
              </span>

              <small>{agent.capabilities.length} capabilities</small>
            </div>
          </article>
        ))}

        {!agents.length && (
          <div className="agent-empty">
            {busy ? 'Loading agents…' : 'No agents registered.'}
          </div>
        )}
      </div>

      <div className="section-head">
        <div>
          <h2>AMBER Reference Calibration</h2>
          <p>
            Genetic optimization of 33 keypoint bone assignments and local transforms
            against five reference views.
          </p>
        </div>

        <span className="agent-runtime-tag">
          <Cpu size={12} /> CLIENT-LOCAL
        </span>
      </div>

      <div className="calibration-layout">
        <section className="agent-panel reference-panel">
          <div className="agent-panel-heading">
            <div>
              <h3>Reference package</h3>
              <p>Predefined annotated rodent images</p>
            </div>
            <FileArchive size={18} />
          </div>

          <label className="agent-field">
            Select reference package
            <select
              value={selectedPackage}
              onChange={e => setSelectedPackage(e.target.value)}
            >
              <option value="">Choose a package…</option>
              {packages.map(p => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>

          {selected ? (
            <>
              <div className="reference-view-grid">
                {selectedViews.map(view => (
                  <div className="reference-view" key={view}>
                    <div className="reference-image-placeholder">
                      <img
                        src={`${api}/api/v1/calibration/reference-packages/${selected.id}/views/${view}`}
                        alt={`${viewNames[view]} reference with desired keypoints`}
                      />
                      <span>{viewNames[view]}</span>
                    </div>
                    <small>{selected.views[view]}</small>
                  </div>
                ))}
              </div>

              <div className="reference-meta">
                <span>
                  <CheckCircle2 size={13} />
                  {selected.keypoint_count} keypoints declared
                </span>
                <span>{selectedViews.length} views</span>
                <span>
                  {new Date(selected.created_at).toLocaleDateString()}
                </span>
              </div>

              {selected.description && (
                <p className="reference-description">
                  {selected.description}
                </p>
              )}

              {selectedViews.length !== 5 && (
                <div className="agent-alert error">
                  <AlertCircle size={16} />
                  <span>
                    This package does not contain all five new views.
                    Upload a package containing Top, Front, Back, Left and Right
                    for five-view calibration.
                  </span>
                </div>
              )}
            </>
          ) : (
            <div className="agent-empty">
              <ImageIcon size={22} />
              <span>No reference package selected.</span>
              <small>
                Import a ZIP containing five annotated views:
                Top, Front, Back, Left and Right.
              </small>
            </div>
          )}

          <div className="upload-control">
            <div className="upload-picker">
              <label htmlFor="amber-reference-zip">
                <Upload size={14} />
                {uploading ? 'Importing…' : 'Select reference ZIP'}
              </label>

              <input
                id="amber-reference-zip"
                type="file"
                accept=".zip,application/zip"
                disabled={uploading}
                onChange={e => {
                  const input = e.currentTarget;
                  const file = input.files?.[0];

                  if (!file) {
                    setError('No ZIP file was selected.');
                    return;
                  }

                  setError('');
                  setNotice(`Selected ${file.name}. Starting upload...`);

                  void uploadPackage(file);

                  input.value = '';
                }}
              />
            </div>

            <small>
              Images and manifest are stored in the local RodeOS data directory.
            </small>
          </div>
        </section>

        <section className="agent-panel optimization-panel">
          <div className="agent-panel-heading">
            <div>
              <h3>Optimization configuration</h3>
              <p>Genetic algorithm parameters</p>
            </div>
            <Dna size={18} />
          </div>

          <div className="optimization-facts">
            <div><span>Chromosome</span><b>33 genes</b></div>
            <div><span>Gene contents</span><b>Bone + local XYZ</b></div>
            <div><span>Bone constraints</span><b>Unrestricted</b></div>
            <div><span>Fitness target</span><b>Five-view resemblance</b></div>
          </div>

          <div className="agent-field">
            <label>Population size <b>{population}</b></label>
            <input
              type="range"
              min="4"
              max="200"
              step="4"
              value={population}
              onChange={e => setPopulation(Number(e.target.value))}
            />
          </div>

          <div className="agent-field">
            <label>Generations <b>{generations}</b></label>
            <input
              type="number"
              min="1"
              max="10000"
              value={generations}
              onChange={e =>
                setGenerations(Math.max(1, Number(e.target.value)))
              }
            />
          </div>

          <div className="agent-field">
            <label>Mutation rate <b>{mutation.toFixed(2)}</b></label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={mutation}
              onChange={e => setMutation(Number(e.target.value))}
            />
          </div>

          <div className="agent-field">
            <label>Crossover rate <b>{crossover.toFixed(2)}</b></label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={crossover}
              onChange={e => setCrossover(Number(e.target.value))}
            />
          </div>

          <button
            className="primary-btn calibration-start"
            disabled={
              starting || !selectedPackage || selectedViews.length !== 5
            }
            onClick={() => void startCalibration()}
          >
            <Play size={14} />
            {starting ? 'Creating run…' : 'Create calibration run'}
          </button>

          <p className="agent-note">
            <ShieldCheck size={13} />
            Candidate configurations are not applied to the production rig by this action.
          </p>
        </section>
      </div>

      <div className="runtime-notice">
        <div className="runtime-notice-icon">
          <AlertCircle size={18} />
        </div>

        <div>
          <b>Local evaluator connection required</b>
          <p>
            {runtime?.message ||
              'Checking local Unreal and visual-evaluation worker status.'}
          </p>
          <small>
            The current Unreal service reports configuration only; it does not
            yet verify a live connection or execute calibration.
          </small>
        </div>

        <span className="agent-status pending">NOT READY</span>
      </div>

      <div className="section-head">
        <div>
          <h2>Calibration run history</h2>
          <p>Persistent run records and execution state.</p>
        </div>
      </div>

      <div className="agent-runs-table">
        <table>
          <thead>
            <tr>
              <th>Run</th>
              <th>Reference package</th>
              <th>Runtime</th>
              <th>Status</th>
              <th>Created</th>
            </tr>
          </thead>

          <tbody>
            {runs.length ? (
              runs.map(run => (
                <tr key={run.id}>
                  <td>
                    <b>{run.id.slice(0, 8)}</b>
                    <small>
                      {run.config.population_size} population ·
                      {' '}{run.config.generations} generations
                    </small>
                  </td>

                  <td>
                    {packages.find(
                      p => p.id === run.reference_package_id
                    )?.name || run.reference_package_id.slice(0, 8)}
                  </td>

                  <td>{run.runtime.replace(/_/g, ' ')}</td>

                  <td>
                    <span className={`agent-status ${run.status}`}>
                      {run.status.replace(/_/g, ' ')}
                    </span>
                  </td>

                  <td>{new Date(run.created_at).toLocaleString()}</td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={5} className="empty">
                  {busy ? 'Loading runs…' : 'No calibration runs yet.'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {latestRun && (
        <div className="latest-run-message">
          <Clock3 size={14} />
          <span>{latestRun.message}</span>
          <a
            href={`${api}/api/v1/calibration/runs/${latestRun.id}`}
            target="_blank"
            rel="noreferrer"
          >
            Run details <ArrowUpRight size={12} />
          </a>
        </div>
      )}

      <div className="agent-api-key">
        <label>
          Local backend API key
          <input
            type="password"
            value={apiKey}
            onChange={e => setApiKey(e.target.value)}
            placeholder="Required for upload and run creation"
            autoComplete="off"
          />
        </label>

        <small>
          Used only for requests in this dashboard session; it is not stored in browser storage.
        </small>
      </div>

      <div className="agent-footnote">
        {calibrationAgent
          ? calibrationAgent.name
          : 'AMBER Reference Calibration'}
        {' '}· Agent orchestration and actual optimization remain disabled
        until the local worker is connected.
      </div>
    </div>
  );
}
