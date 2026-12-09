import React, { useCallback, useEffect, useState } from 'react';
import { KaggleRunnerView } from './components/KaggleRunnerView';
import { KillGateLabView } from './components/KillGateLabView';
import { OverviewView, TestRunReport } from './components/OverviewView';
import { RepoFileEntry, TasksCodeView } from './components/TasksCodeView';
import { ThetaBridgeView } from './components/ThetaBridgeView';

type NavSection = 'overview' | 'lab' | 'tasks' | 'theta' | 'kaggle';

const NAV_ITEMS: Array<{ id: NavSection; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'lab', label: 'Kill-Gate Lab' },
  { id: 'tasks', label: 'Tasks & Code' },
  { id: 'theta', label: 'Theta Bridge' },
  { id: 'kaggle', label: 'Kaggle Runner' },
];

export const App: React.FC = () => {
  const [section, setSection] = useState<NavSection>('overview');
  const [files, setFiles] = useState<RepoFileEntry[]>([]);
  const [selectedFile, setSelectedFile] = useState<string>('src/canonicalize.py');
  const [hasKaggleCredentials, setHasKaggleCredentials] = useState<boolean>(false);
  const [kaggleUsername, setKaggleUsername] = useState<string | null>(null);
  const [testReport, setTestReport] = useState<TestRunReport | null>(null);
  const [runningTests, setRunningTests] = useState<boolean>(false);

  useEffect(() => {
    fetch('/api/repo')
      .then((r) => r.json())
      .then((data) => {
        if (Array.isArray(data.files)) {
          setFiles(data.files);
        }
        if (data.environment) {
          setHasKaggleCredentials(Boolean(data.environment.hasKaggleCredentials));
          if (typeof data.environment.kaggleUsername === 'string' && data.environment.kaggleUsername) {
            setKaggleUsername(data.environment.kaggleUsername);
          }
        }
      })
      .catch(() => {
        // Handled cleanly in views
      });
  }, []);

  const handleRunTests = useCallback(async () => {
    setRunningTests(true);
    setSection('overview');
    try {
      const resp = await fetch('/api/run-tests', { method: 'POST' });
      const data = (await resp.json()) as TestRunReport;
      setTestReport(data);
    } catch {
      // Keep previous report on transient failure
    } finally {
      setRunningTests(false);
    }
  }, []);

  const handleInspectFile = useCallback((path: string) => {
    setSelectedFile(path);
    setSection('tasks');
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-20 bg-white/95 backdrop-blur-sm border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setSection('overview')}
            className="text-base font-semibold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            Platonic CRISPR
          </button>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-6 text-sm font-medium">
            {NAV_ITEMS.map((item) => {
              const active = section === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setSection(item.id)}
                  className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 cursor-pointer ${
                    active
                      ? 'text-slate-900 border-blue-600'
                      : 'text-slate-500 border-transparent hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={handleRunTests}
              disabled={runningTests}
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {runningTests ? 'Running Suite...' : 'Run Test Suite'}
            </button>
          </div>
        </div>

        {/* Compact mobile navigation row */}
        <div className="md:hidden border-t border-slate-100 px-4 py-2 flex items-center gap-4 overflow-x-auto text-xs font-medium">
          {NAV_ITEMS.map((item) => {
            const active = section === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setSection(item.id)}
                className={`whitespace-nowrap shrink-0 pb-0.5 border-b-2 cursor-pointer ${
                  active ? 'text-slate-900 border-blue-600' : 'text-slate-500 border-transparent'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {section === 'overview' && (
          <OverviewView
            fileCount={files.length}
            testReport={testReport}
            runningTests={runningTests}
            onRunTests={handleRunTests}
            onInspectFile={handleInspectFile}
          />
        )}
        {section === 'lab' && <KillGateLabView />}
        {section === 'tasks' && (
          <TasksCodeView
            files={files}
            selectedFile={selectedFile}
            onSelectFile={setSelectedFile}
          />
        )}
        {section === 'theta' && <ThetaBridgeView onInspectFile={handleInspectFile} />}
        {section === 'kaggle' && (
          <KaggleRunnerView
            hasKaggleCredentials={hasKaggleCredentials}
            kaggleUsername={kaggleUsername}
          />
        )}
      </main>
    </div>
  );
};

export default App;
