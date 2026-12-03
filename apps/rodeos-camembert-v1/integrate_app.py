from pathlib import Path

app = Path('apps/rodeos-camembert-v1/frontend/src/App.tsx')
if not app.exists():
    app = Path('frontend/src/App.tsx')
if not app.exists():
    raise SystemExit('Could not find apps/rodeos-camembert-v1/frontend/src/App.tsx. Run this script from the rodeos repository root or the Camembert application folder.')
s = app.read_text(encoding='utf-8')

replacements = [
    ("  Boxes,\n", "  Boxes,\n  Bot,\n"),
    ("} from 'lucide-react';\n", "} from 'lucide-react';\nimport AgentsPage from './AgentsPage';\nimport './agents-workspace.css';\n"),
    ("  ['Simulation', Boxes],\n", "  ['Simulation', Boxes],\n  ['Agents', Bot],\n"),
    ("                {active === 'Overview'\n                  ? 'Research overview'\n                  : active}", "                {active === 'Overview'\n                  ? 'Research overview'\n                  : active === 'Agents' ? 'Agent management' : active}"),
    ("                {active === 'Overview'\n                  ? 'A unified workspace for experiments, evidence, simulation and decisions.'\n                  : 'RodeOS operational workspace'}", "                {active === 'Overview'\n                  ? 'A unified workspace for experiments, evidence, simulation and decisions.'\n                  : active === 'Agents' ? 'Manage local and hosted agents, models and calibration workflows.' : 'RodeOS operational workspace'}"),
    ("            <button\n              className=\"primary-btn\"\n              onClick={() => setShowAdd(true)}\n            >\n              <Plus size={16} /> New record\n            </button>", "            {active !== 'Agents' && (\n              <button\n                className=\"primary-btn\"\n                onClick={() => setShowAdd(true)}\n              >\n                <Plus size={16} /> New record\n              </button>\n            )}"),
    ("          {error && (\n", "          {active === 'Agents' ? <AgentsPage api={API} /> : <>\n          {error && (\n"),
    ("          </footer>\n        </div>\n      </main>", "          </footer>\n          </>}\n        </div>\n      </main>"),
]

for old, new in replacements:
    count = s.count(old)
    if count != 1:
        raise SystemExit(f'App.tsx integration stopped safely: expected one occurrence of anchor, found {count}: {old[:90]!r}')
    s = s.replace(old, new, 1)

app.write_text(s, encoding='utf-8')
print('Integrated Agents navigation and workspace into frontend/src/App.tsx')
