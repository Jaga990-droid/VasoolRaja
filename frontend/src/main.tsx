import React, {FormEvent, useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import './styles.css';
import {
  AGENT_CHIP_LABEL, EVIDENCE_STRENGTH_COLOR, HEALTH_COLOR, LIFECYCLE_LABEL,
  RECOVERY_ACTION_LABEL, RISK_LABEL, VERIFICATION_STATUS_LABEL,
  CaseHealth, EvidenceStrength, caseHealthFromStatus, evidenceStrength, translateStatus,
} from './labels';

const API = 'http://localhost:8000/api/v1';

// ── Domain types ─────────────────────────────────────────────────────────────
type CaseItem = {case_id: string; customer: string; documents?: unknown[]};
type AttentionCase = {
  case_id: string; customer: string; lifecycle: string; outstanding: number;
  days_overdue: number; risk: string; attention_reason: string; issue_count: number;
  evidence_health: number; verification_status: string; recommended_action?: string;
  what_to_do?: string;
};
type Summary = {
  total_cases: number; attention_cases: number; healthy_cases: number;
  total_invoice: number; total_paid: number; total_credits: number;
  total_outstanding: number; unresolved_conflicts: number; missing_evidence: number;
  pending_approval: number;
};
type Aging = {bucket: string; case_count: number; amount: number};
type Issue = {label: string; count: number};
type EventItem = {event_id: string; event_type: string; agent: string; lifecycle: string; message: string; evidence_ids: string[]; created_at: string};
type Structured = {
  answer: string; summary: string;
  answer_type?: string;
  agent_checks?: string[];
  key_findings: string[]; financial_breakdown: Record<string, string>;
  evidence: string[]; risks: string[]; recommended_action?: string;
  next_steps: string[]; source_agents: string[]; confidence: number;
};
type Message = {message_id: string; role: 'user'|'assistant'; content: string; tools_used: string[]; evidence_ids: string[]; structured_response?: Structured; created_at: string};
type Verification = {status: string; human_review_required: boolean; unresolved_conflicts: string[]; missing_evidence: string[]; financial_state?: {invoice_principal: number; verified_payments: number; approved_credits: number; verified_contractual_deductions: number; verified_outstanding: number; is_final: boolean}};
type Recommendation = {primary_action: string; rationale: string; confidence: number; evidence_ids: string[]};
type Run = {case_id: string; lifecycle: string; route: string[]; tools_used: string[]; events: EventItem[]; verification?: Verification; recommendation?: Recommendation; supervisor_message: string};
type EvidenceClaim = {claim_id: string; claim: string; status: string; evidence_strength: string; support_score: number; contradiction_score: number; supporting_evidence: {evidence_id: string; document_name: string; extracted_text: string}[]; contradicting_evidence: {evidence_id: string; document_name: string; extracted_text: string}[]; missing_evidence: string[]; reasoning: string};
type EvidenceFinding = {statistics: Record<string, number|Record<string, number>>; findings: EvidenceClaim[]; confidence: number; requires_review: boolean};
type DatasetAnalysis = {total_cases: number; completed_cases: number; failed_cases: number; analysis_complete: boolean; errors: string[]};
type StructuredFinding = {subject: string; status: string; detail: string; evidence_ids: string[]; confidence: number};
type StructuredAgentResult = {
  agent_name: string; case_id: string; status: string; summary: string;
  findings: StructuredFinding[]; statistics: Record<string, number|string|boolean>;
  evidence_ids: string[]; warnings: string[]; errors: string[]; confidence: number;
  requires_review: boolean; provider: string;
};
type CaseDocument = {id: string; name: string; size: number; mime_type?: string; metadata?: Record<string, string>};

const AGENTS = [['document','Document Intelligence'],['payment','Payment Reconciliation'],['contract','Contract Intelligence'],['evidence','Evidence'],['verification','Verification'],['recovery','Recovery Strategist'],['supervisor','AI Supervisor']] as const;

// ── Utilities ─────────────────────────────────────────────────────────────────
async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, init);
  if (!response.ok) {const body = await response.json().catch(() => ({})); throw new Error(body.detail || `Request failed (${response.status})`)}
  return response.json();
}
const money = (value?: number|string) => value == null ? '—' : new Intl.NumberFormat('en-IN', {style: 'currency', currency: 'INR', maximumFractionDigits: 0}).format(Number(value));
const pct = (value?: number) => `${Math.round((value || 0) * (value != null && value <= 1 ? 100 : 1))}%`;
const title = (value?: string) => (value || 'Not available').replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());

// ── Base UI components ────────────────────────────────────────────────────────
function Icon({name}: {name: string}) {
  const paths: Record<string, string> = {
    dashboard: 'M3 3h7v7H3zM14 3h7v4h-7zM14 11h7v10h-7zM3 14h7v7H3z',
    cases: 'M4 5h16v15H4zM8 5V3h8v2M8 10h8M8 14h5',
    agent: 'M12 3a3 3 0 1 0 0 6 3 3 0 0 0 0-6ZM5 20c0-4 3-7 7-7s7 3 7 7M4 11h3M17 11h3',
    chat: 'M4 4h16v12H8l-4 4zM8 8h8M8 12h5',
    check: 'M20 6L9 17l-5-5',
    info: 'M12 16v-4M12 8h.01',
  };
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d={paths[name] || paths.agent}/></svg>;
}

function RiskBadge({value}: {value?: string}) {
  const v = value?.toLowerCase() || '';
  const label = RISK_LABEL[v] || title(value);
  return <span className={`badge risk-${v}`}>{label}</span>;
}

function StatusBadge({value}: {value?: string}) {
  const v = value?.toLowerCase() || '';
  const label = VERIFICATION_STATUS_LABEL[v] || translateStatus(v);
  return <span className={`badge status-${v}`}>{label}</span>;
}

function HealthBadge({health}: {health: CaseHealth}) {
  return <span className="health-badge" style={{background: HEALTH_COLOR[health] + '22', color: HEALTH_COLOR[health], borderColor: HEALTH_COLOR[health] + '55'}}>{health}</span>;
}

function EvidencePill({pctValue}: {pctValue: number}) {
  const label: EvidenceStrength = evidenceStrength(pctValue);
  const color = EVIDENCE_STRENGTH_COLOR[label];
  return (
    <div className="evidence-pill">
      <span style={{color, fontWeight: 700}}>{label}</span>
      <small style={{color: '#8898b0'}}>{pctValue}%</small>
    </div>
  );
}

function Donut({values, centerLabel}: {values: {label: string; value: number; color: string}[]; centerLabel: string}) {
  const total = values.reduce((sum, item) => sum + item.value, 0);
  return (
    <div className="donut-wrap">
      <div className="rechart-donut">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie data={values} dataKey="value" nameKey="label" innerRadius={52} outerRadius={76} paddingAngle={2}>
              {values.map(item => <Cell key={item.label} fill={item.color}/>) }
            </Pie>
            <Tooltip/>
          </PieChart>
        </ResponsiveContainer>
        <div className="donut-center"><strong>{total}</strong><span>{centerLabel}</span></div>
      </div>
      <div className="legend">{values.map(i => <span key={i.label}><i style={{background: i.color}}/>{i.label}<b>{i.value}</b></span>)}</div>
    </div>
  );
}

function Bars({items, valueKey = 'count'}: {items: Record<string, any>[]; valueKey?: string}) {
  const data = items.map(item => ({
    label: item.label || item.bucket,
    value: Number(item[valueKey] ?? item.value ?? 0),
  }));
  return (
    <div className="rechart-bars">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{top: 4, right: 28, bottom: 4, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e7edf5"/>
          <XAxis type="number" tickFormatter={valueKey === 'amount' ? value => `₹${Math.round(Number(value) / 1000)}k` : undefined}/>
          <YAxis type="category" dataKey="label" width={88} tick={{fontSize: 11}}/>
          <Tooltip formatter={value => valueKey === 'amount' ? money(Number(value)) : Number(value)}/>
          <Bar dataKey="value" fill="#2563eb" radius={[0, 5, 5, 0]}/>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function Empty({children}: {children: React.ReactNode}) {
  return (
    <div className="empty-state">
      <span>✓</span><h3>All clear</h3><p>{children}</p>
    </div>
  );
}

// ── Shell ─────────────────────────────────────────────────────────────────────
function Shell({page, setPage, children}: {page: string; setPage: (v: string) => void; children: React.ReactNode}) {
  const nav = (path: string) => (event: React.MouseEvent) => {event.preventDefault(); window.location.hash = path; setPage(path)};
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div>VR</div><span><b>Vasool Raja</b><small>Recovery intelligence</small></span></div>
        <nav>
          <a className={page === '/dashboard' ? 'active' : ''} href="#/dashboard" onClick={nav('/dashboard')}><Icon name="dashboard"/>Dashboard</a>
          <a className={page === '/cases' ? 'active' : ''} href="#/cases" onClick={nav('/cases')}><Icon name="cases"/>All Cases</a>
          <p>AI agents</p>
          {AGENTS.slice(0, 6).map(([key, label]) => (
            <a className={page === `/agents/${key}` ? 'active' : ''} href={`#/agents/${key}`} onClick={nav(`/agents/${key}`)} key={key}>
              <Icon name="agent"/>{label}
            </a>
          ))}
          <p>Workspace</p>
          <a className={page === '/supervisor' ? 'active' : ''} href="#/supervisor" onClick={nav('/supervisor')}><Icon name="chat"/>AI Supervisor</a>
        </nav>
        <div className="system"><i/>System operational<small>Local secure workspace</small></div>
      </aside>
      <div className="page">
        <header className="topbar">
          <span className="crumb">Recovery command center</span>
          <div className="top-actions">
            <span className="live"><i/>Live</span>
            <button className="icon-button" aria-label="Notifications">◌</button>
            <div className="avatar">AR</div>
          </div>
        </header>
        {children}
      </div>
    </div>
  );
}

// ── KPI + Card helpers ────────────────────────────────────────────────────────
function Kpi({label, value, note, tone = 'navy'}: {label: string; value: string; note: string; tone?: string}) {
  return <article className={`kpi ${tone}`}><span>{label}</span><strong>{value}</strong><small>{note}</small></article>;
}
function CardHead({title: heading, meta}: {title: string; meta: string}) {
  return (
    <div className="card-head">
      <div><h2>{heading}</h2><p>{meta}</p></div>
      <button aria-label="More options">•••</button>
    </div>
  );
}
function PageHead({eyebrow, heading, sub, action}: {eyebrow: string; heading: string; sub: string; action?: React.ReactNode}) {
  return (
    <header className="page-head">
      <div><span>{eyebrow}</span><h1>{heading}</h1><p>{sub}</p></div>
      {action && <div className="page-action">{action}</div>}
    </header>
  );
}
function PageError({text}: {text: string}) {
  return <main className="content"><div className="alert error"><b>Unable to load this view.</b> {text}</div></main>;
}
function agentDescription(agent: string) {
  return ({
    document: 'Document classification, extraction quality, missing fields, and source confidence.',
    payment: 'Verified payments, unmatched transactions, duplicates, credits, and unresolved value.',
    contract: 'Commercial clauses, deduction rights, ambiguities, missing terms, and conflicts.',
    evidence: 'Supporting and contradicting evidence linked across documents and specialist claims.',
    verification: 'Independent evidence checks, conflict decisions, and verified financial state.',
    recovery: 'Safe next actions, risk-aware recommendations, and pending human approvals.',
    supervisor: 'Seven-agent orchestration and structured user-facing case intelligence.',
  } as Record<string, string>)[agent] || '';
}

// ── Dashboard ─────────────────────────────────────────────────────────────────
function Dashboard({refreshToken, onOpenCase, onCaseCreated}: {refreshToken: number; onOpenCase: (id: string) => void; onCaseCreated: () => Promise<void>}) {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [attention, setAttention] = useState<AttentionCase[]>([]);
  const [aging, setAging] = useState<Aging[]>([]);
  const [issues, setIssues] = useState<Issue[]>([]);
  const [error, setError] = useState('');
  const [expandedReason, setExpandedReason] = useState<string | null>(null);
  const [showUpload, setShowUpload] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      api<Summary>('/dashboard/summary', {signal: controller.signal}),
      api<AttentionCase[]>('/dashboard/attention', {signal: controller.signal}),
      api<Aging[]>('/dashboard/aging', {signal: controller.signal}),
      api<Issue[]>('/dashboard/issues', {signal: controller.signal}),
    ]).then(([a, b, c, d]) => {setSummary(a); setAttention(b); setAging(c); setIssues(d); setError('')})
      .catch(e => {if (e.name !== 'AbortError') setError(e.message)});
    return () => controller.abort();
  }, [refreshToken]);

  if (error) return <PageError text={error}/>;

  return (
    <main className="content">
      <PageHead
        eyebrow="Command center"
        heading="Receivables requiring attention"
        sub="These cases need your attention because of payment issues, missing evidence, disputes or recovery risk."
        action={<button onClick={() => setShowUpload(true)}>+ Investigate Receivable</button>}
      />
      {showUpload && <NewInvestigation onClose={() => setShowUpload(false)} onComplete={async id => {await onCaseCreated(); setShowUpload(false); onOpenCase(id)}}/>}
      <section className="kpi-grid">
        <Kpi
          label="Verified Amount to Recover"
          value={money(summary?.total_outstanding)}
          note={`${summary?.attention_cases || 0} cases need attention`}
          tone="blue"
        />
        <Kpi
          label="Total Receivables Checked"
          value={money(summary?.total_invoice)}
          note={`${summary?.total_cases || 0} cases in portfolio`}
        />
        <Kpi
          label="Issues Still Unresolved"
          value={String(summary?.unresolved_conflicts || 0)}
          note={`${summary?.missing_evidence || 0} missing or unclear evidence`}
          tone={(summary?.unresolved_conflicts || 0) > 0 ? 'amber' : 'green'}
        />
        <Kpi
          label="Waiting for Your Approval"
          value={String(summary?.pending_approval || 0)}
          note="Cases where your decision is required"
          tone="violet"
        />
      </section>

      <section className="visual-grid">
        <article className="card chart-card">
          <CardHead title="Receivables aging" meta="Verified amount to recover by overdue period"/>
          <Bars items={aging} valueKey="amount"/>
        </article>
        <article className="card chart-card">
          <CardHead title="Issue distribution" meta="Types of issues found across all cases"/>
          {issues.length
            ? <Donut
                values={issues.map((i, index) => ({label: i.label, value: i.count, color: ['#2563eb','#f59e0b','#ef4444','#7c3aed','#0ea5e9'][index % 5]}))}
                centerLabel="issues"
              />
            : <Empty>No investigation issues detected.</Empty>
          }
        </article>
      </section>

      <section className="card chart-card portfolio-chart">
        <CardHead title="Risk and evidence confidence by case" meta="Real Evidence Agent confidence and risk level across the ten supplied cases"/>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={attention.map(item => ({
            case_id: item.case_id,
            evidence: item.evidence_health,
            risk: item.risk === 'high' ? 100 : item.risk === 'medium' ? 60 : 25,
          }))} margin={{top: 8, right: 14, left: 0, bottom: 4}}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e7edf5"/>
            <XAxis dataKey="case_id" tick={{fontSize: 10}}/>
            <YAxis domain={[0, 100]} tickFormatter={value => `${value}%`} tick={{fontSize: 10}}/>
            <Tooltip formatter={value => `${value}%`}/>
            <Legend/>
            <Bar dataKey="evidence" name="Evidence confidence" fill="#2563eb" radius={[4, 4, 0, 0]}/>
            <Bar dataKey="risk" name="Risk level" fill="#f59e0b" radius={[4, 4, 0, 0]}/>
          </BarChart>
        </ResponsiveContainer>
      </section>

      <section className="card table-card">
        <CardHead title="Attention queue" meta="Only cases requiring investigation or action"/>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Customer</th>
                <th>Why It Needs Attention</th>
                <th>Amount to Recover</th>
                <th>Evidence</th>
                <th>Risk</th>
                <th>What to Do</th>
              </tr>
            </thead>
            <tbody>
              {attention.map(i => {
                const reasonKey = i.case_id;
                const isExpanded = expandedReason === reasonKey;
                return (
                  <tr key={i.case_id} onClick={() => onOpenCase(i.case_id)} tabIndex={0}>
                    <td>
                      <b className="case-link">{i.customer || i.case_id}</b>
                      <small className="case-sub-id">{i.case_id}</small>
                    </td>
                    <td>{i.customer}</td>
                    <td>
                      <div className="reason-cell">
                        <span className="issue-dot"/>
                        <span className="reason-text">{i.attention_reason}</span>
                        {i.issue_count > 1 && (
                          <button
                            className="details-toggle"
                            onClick={e => {e.stopPropagation(); setExpandedReason(isExpanded ? null : reasonKey)}}
                          >
                            {isExpanded ? 'Hide' : `+${i.issue_count - 1} more`}
                          </button>
                        )}
                      </div>
                      {isExpanded && (
                        <div className="reason-detail" onClick={e => e.stopPropagation()}>
                          <small><b>Verification status:</b> {VERIFICATION_STATUS_LABEL[i.verification_status] || translateStatus(i.verification_status)}</small>
                          <small><b>Days overdue:</b> {i.days_overdue}</small>
                          <small><b>Total issues:</b> {i.issue_count}</small>
                        </div>
                      )}
                    </td>
                    <td className="numeric">{money(i.outstanding)}</td>
                    <td><EvidencePill pctValue={i.evidence_health}/></td>
                    <td><RiskBadge value={i.risk}/></td>
                    <td>
                      <span className="what-to-do">{i.what_to_do || (RECOVERY_ACTION_LABEL[i.recommended_action || '']) || 'Review case'}</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {!attention.length && <Empty>Everything looks healthy. No receivables currently require investigation.</Empty>}
      </section>
    </main>
  );
}

function NewInvestigation({onClose, onComplete}: {onClose: () => void; onComplete: (caseId: string) => Promise<void>}) {
  const [customer, setCustomer] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!customer.trim() || !files.length) return;
    setBusy(true); setError('');
    try {
      const created = await api<CaseItem>('/cases', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({customer: customer.trim()})});
      for (const file of files) {
        const body = new FormData(); body.append('file', file);
        await api(`/cases/${created.case_id}/documents`, {method: 'POST', body});
      }
      await api(`/cases/${created.case_id}/investigate`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({days_overdue: 45})});
      await onComplete(created.case_id);
    } catch (e) {setError((e as Error).message)} finally {setBusy(false)}
  };
  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={e => {if (e.target === e.currentTarget) onClose()}}>
      <form className="modal-card" onSubmit={submit}>
        <div className="modal-head"><div><h2>Investigate a receivable</h2><p>Add the available source documents. The AI will run every specialist check automatically.</p></div><button type="button" className="modal-close" onClick={onClose}>×</button></div>
        <label>Customer or account name<input value={customer} onChange={e => setCustomer(e.target.value)} placeholder="Example: Acme Retail" required/></label>
        <label>Case documents<input type="file" multiple onChange={e => setFiles(Array.from(e.target.files || []))} accept=".pdf,.txt,.csv,.png,.jpg,.jpeg" required/></label>
        <small>{files.length ? `${files.length} document${files.length === 1 ? '' : 's'} selected` : 'Upload invoices, payment records, contracts, credit notes, or supporting evidence.'}</small>
        {error && <div className="alert error">{error}</div>}
        <div className="modal-actions"><button type="button" className="reject-btn" onClick={onClose} disabled={busy}>Cancel</button><button disabled={busy || !customer.trim() || !files.length}>{busy ? 'AI is investigating…' : 'Upload and investigate'}</button></div>
      </form>
    </div>
  );
}

// ── All Cases ─────────────────────────────────────────────────────────────────
function AllCases({cases, onOpenCase}: {cases: CaseItem[]; onOpenCase: (id: string) => void}) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<'All' | CaseHealth>('All');
  const [attentionIds, setAttentionIds] = useState<Set<string>>(new Set());
  const [verificationMap, setVerificationMap] = useState<Record<string, {status: string; lifecycle: string; invoice: number; outstanding: number}>>({});

  useEffect(() => {
    api<AttentionCase[]>('/dashboard/attention').then(data => {
      setAttentionIds(new Set(data.map(i => i.case_id)));
      const map: Record<string, {status: string; lifecycle: string; invoice: number; outstanding: number}> = {};
      data.forEach(i => {map[i.case_id] = {status: i.verification_status, lifecycle: i.lifecycle, invoice: i.outstanding, outstanding: i.outstanding}});
      setVerificationMap(map);
    }).catch(() => {});
  }, []);

  const withHealth = useMemo(() => cases.map(c => {
    const info = verificationMap[c.case_id];
    const health = caseHealthFromStatus(info?.status || 'not_run', attentionIds.has(c.case_id), info?.lifecycle || 'new');
    return {...c, health, outstanding: info?.outstanding || 0};
  }), [cases, attentionIds, verificationMap]);

  const visible = useMemo(() => withHealth.filter(i => {
    const matchesQuery = `${i.case_id} ${i.customer}`.toLowerCase().includes(query.toLowerCase());
    const matchesFilter = filter === 'All' || i.health === filter;
    return matchesQuery && matchesFilter;
  }), [withHealth, query, filter]);

  const HEALTH_FILTERS: (CaseHealth | 'All')[] = ['All', 'Healthy', 'Needs Attention', 'Under Review', 'Resolved'];

  return (
    <main className="content">
      <PageHead
        eyebrow="Portfolio"
        heading="All Cases"
        sub="Your complete receivables portfolio. Use filters to focus on what needs action."
        action={<input className="search" value={query} onChange={e => setQuery(e.target.value)} placeholder="Search cases…"/>}
      />
      <div className="filter-tabs">
        {HEALTH_FILTERS.map(f => (
          <button key={f} className={filter === f ? 'active' : ''} onClick={() => setFilter(f as typeof filter)}>
            {f}
            <span className="filter-count">{f === 'All' ? withHealth.length : withHealth.filter(c => c.health === f).length}</span>
          </button>
        ))}
      </div>
      <section className="card table-card">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Customer</th>
                <th>Amount to Recover</th>
                <th>Health</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {visible.map(i => (
                <tr key={i.case_id}>
                  <td><b>{i.case_id}</b></td>
                  <td>{i.customer}</td>
                  <td className="numeric">{money(i.outstanding)}</td>
                  <td><HealthBadge health={i.health}/></td>
                  <td><StatusBadge value={verificationMap[i.case_id]?.status || 'not_run'}/></td>
                  <td><button className="link-button" onClick={() => onOpenCase(i.case_id)}>Open case →</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!visible.length && <Empty>No cases match your current filter.</Empty>}
      </section>
    </main>
  );
}

// ── Agent Page ────────────────────────────────────────────────────────────────
function AgentPage({agent}: {agent: string}) {
  const [stats, setStats] = useState<Record<string, any> | null>(null);
  const [attention, setAttention] = useState<AttentionCase[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      api<Record<string, any>>(`/agents/${agent}/stats`, {signal: controller.signal}),
      api<AttentionCase[]>('/dashboard/attention', {signal: controller.signal}),
    ]).then(([s, a]) => {setStats(s); setAttention(a)}).catch(e => {if (e.name !== 'AbortError') setError(e.message)});
    return () => controller.abort();
  }, [agent]);

  const label = AGENTS.find(i => i[0] === agent)?.[1] || title(agent);
  if (error) return <PageError text={error}/>;

  const distribution = (stats?.distribution || stats?.decisions || stats?.statuses || stats?.claims || stats?.actions || {}) as Record<string, number>;
  const entries = Object.entries(distribution).map(([name, value]) => ({label: translateStatus(name), value: Number(value)}));
  const top = Object.entries(stats || {}).filter(([, value]) => typeof value === 'number').slice(0, 4);

  // Filter attention cases relevant to this agent
  const relevantAttention = attention.filter(c => {
    if (agent === 'payment') return c.attention_reason.toLowerCase().includes('payment') || c.recommended_action?.includes('payment') || c.recommended_action?.includes('reconcile');
    if (agent === 'contract') return c.attention_reason.toLowerCase().includes('contract') || c.attention_reason.toLowerCase().includes('deduction');
    if (agent === 'evidence') return c.evidence_health < 60 || c.attention_reason.toLowerCase().includes('evidence') || c.attention_reason.toLowerCase().includes('document');
    if (agent === 'verification') return c.verification_status !== 'verified' && c.verification_status !== 'conflict_resolved';
    if (agent === 'recovery') return !!c.recommended_action;
    return true;
  }).slice(0, 5);

  return (
    <main className="content">
      <PageHead eyebrow="Specialist intelligence" heading={`${label} Agent`} sub={agentDescription(agent)}/>
      <section className="kpi-grid compact">
        {top.map(([name, value], index) => (
          <Kpi key={name} label={translateStatus(name)} value={name.includes('amount') ? money(value as number) : String(value)} note="Computed from current findings" tone={['blue','green','amber','violet'][index]}/>
        ))}
      </section>
      <section className="visual-grid">
        <article className="card chart-card">
          <CardHead title={`${label} results`} meta="Current result distribution"/>
          {entries.length
            ? <Donut values={entries.map((i, index) => ({...i, color: ['#2563eb','#10b981','#f59e0b','#ef4444','#7c3aed','#0ea5e9'][index % 6]}))} centerLabel="results"/>
            : <Empty>Run an investigation to populate agent analytics.</Empty>
          }
        </article>
        <article className="card chart-card">
          <CardHead title="Distribution" meta="Computed backend statistics"/>
          {entries.length ? <Bars items={entries}/> : <Empty>No findings are available yet.</Empty>}
        </article>
      </section>
      {relevantAttention.length > 0 && (
        <section className="card table-card agent-attention">
          <CardHead title="Cases needing attention" meta={`Cases where the ${label} agent flagged an issue`}/>
          <div className="table-scroll">
            <table>
              <thead><tr><th>Case</th><th>Customer</th><th>Why It Needs Attention</th><th>Amount to Recover</th><th>Evidence</th><th>Risk</th></tr></thead>
              <tbody>
                {relevantAttention.map(i => (
                  <tr key={i.case_id}>
                    <td><b className="case-link">{i.case_id}</b></td>
                    <td>{i.customer}</td>
                    <td><span className="issue-dot"/> {i.attention_reason}</td>
                    <td className="numeric">{money(i.outstanding)}</td>
                    <td><EvidencePill pctValue={i.evidence_health}/></td>
                    <td><RiskBadge value={i.risk}/></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {agent === 'evidence' && <EvidenceExplainer/>}
    </main>
  );
}

function EvidenceExplainer() {
  return (
    <section className="card relationship">
      <CardHead title="Evidence relationship model" meta="Evidence links claims; Verification decides truth"/>
      <div className="relationship-flow">
        <div className="node claim">Claim</div>
        <div className="connector"/>
        <div className="branches">
          <div className="node support">Supporting evidence</div>
          <div className="node contradict">Contradicting evidence</div>
        </div>
        <div className="connector"/>
        <div className="node verify">Independent Verification</div>
      </div>
    </section>
  );
}

// ── Case Workspace ────────────────────────────────────────────────────────────
function CaseWorkspace({caseId, onRefresh}: {caseId: string; onRefresh: () => void}) {
  const [run, setRun] = useState<Run | null>(null);
  const [evidence, setEvidence] = useState<EvidenceFinding | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [tab, setTab] = useState('overview');
  const [agentResults, setAgentResults] = useState<Record<string, StructuredAgentResult | null>>({});
  const [documents, setDocuments] = useState<CaseDocument[]>([]);

  const load = useCallback(async () => {
    const [a, b, payment, contract, document, docs] = await Promise.allSettled([
      api<Run>(`/cases/${caseId}/supervisor`),
      api<EvidenceFinding>(`/cases/${caseId}/evidence/finding`),
      api<StructuredAgentResult>(`/cases/${caseId}/agents/payment_reconciliation/result`),
      api<StructuredAgentResult>(`/cases/${caseId}/agents/contract_intelligence/result`),
      api<StructuredAgentResult>(`/cases/${caseId}/agents/document_intelligence/result`),
      api<CaseDocument[]>(`/cases/${caseId}/documents`),
    ]);
    setRun(a.status === 'fulfilled' ? a.value : null);
    setEvidence(b.status === 'fulfilled' ? b.value : null);
    setAgentResults({payments: payment.status === 'fulfilled' ? payment.value : null, contract: contract.status === 'fulfilled' ? contract.value : null, documents: document.status === 'fulfilled' ? document.value : null});
    setDocuments(docs.status === 'fulfilled' ? docs.value : []);
  }, [caseId]);

  useEffect(() => {void load()}, [load]);

  const investigate = async () => {
    setBusy(true); setError('');
    try {
      const result = await api<Run>(`/cases/${caseId}/investigate`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({days_overdue: 45})});
      setRun(result);
      await load();
      onRefresh();
    } catch (e) {setError((e as Error).message)} finally {setBusy(false)}
  };

  const financial = run?.verification?.financial_state;

  return (
    <main className="content">
      <PageHead
        eyebrow="Case workspace"
        heading={caseId}
        sub="Financial state, evidence, verification, and recovery action in one review surface."
        action={<button onClick={investigate} disabled={busy}>{busy ? 'Investigating…' : run ? 'Refresh investigation' : 'Start investigation'}</button>}
      />
      {error && <div className="alert error">{error}</div>}
      <section className="kpi-grid">
        <Kpi label="Original Invoice" value={money(financial?.invoice_principal)} note="Evidence-backed principal"/>
        <Kpi label="Verified Payments" value={money(financial?.verified_payments)} note="Matched and confirmed" tone="green"/>
        <Kpi label="Approved Credits" value={money(financial?.approved_credits)} note="Applied credit notes" tone="violet"/>
        <Kpi label="Verified Amount to Recover" value={money(financial?.verified_outstanding)} note={financial?.is_final ? 'Final state' : 'Review required'} tone="blue"/>
      </section>
      <div className="tabs">
        {['overview','payments','contract','evidence','verification','recommendation','documents','ai supervisor'].map(i => (
          <button className={tab === i ? 'active' : ''} onClick={() => setTab(i)} key={i}>{title(i)}</button>
        ))}
      </div>
      <section className="case-grid">
        <article className="card case-main">
          {tab === 'overview' && <CaseOverview run={run} evidence={evidence}/>}
          {tab === 'evidence' && <EvidenceClaims evidence={evidence}/>}
          {tab === 'verification' && <VerificationPanel finding={run?.verification}/>}
          {tab === 'recommendation' && <RecommendationPanel recommendation={run?.recommendation}/>}
          {tab === 'ai supervisor' && <SupervisorChat caseId={caseId}/>}
          {tab === 'payments' && <SpecialistResultPanel titleText="Payment reconciliation" result={agentResults.payments}/>}
          {tab === 'contract' && <SpecialistResultPanel titleText="Contract intelligence" result={agentResults.contract}/>}
          {tab === 'documents' && <DocumentsPanel documents={documents} result={agentResults.documents}/>}
        </article>
        <aside className="card compact-flow">
          <CardHead title="Checks completed" meta="Investigation progress"/>
          {['Document Intelligence','Payment Reconciliation','Contract Intelligence','Evidence','Verification','Recovery Strategy','Supervisor'].map(name => (
            <div key={name}>
              <span>{AGENT_CHIP_LABEL[name] || name}</span>
              <b className={run?.events.some(e => e.agent === name) ? 'done' : ''}>{run?.events.some(e => e.agent === name) ? '✓' : '—'}</b>
            </div>
          ))}
        </aside>
      </section>
    </main>
  );
}

function CaseOverview({run, evidence}: {run: Run | null; evidence: EvidenceFinding | null}) {
  const stats = evidence?.statistics || {};
  const financial = run?.verification?.financial_state;
  const financeData = [
    {label: 'Verified payments', value: Number(financial?.verified_payments || 0), color: '#10b981'},
    {label: 'Valid credits', value: Number(financial?.approved_credits || 0), color: '#7c3aed'},
    {label: 'Outstanding', value: Number(financial?.verified_outstanding || 0), color: '#2563eb'},
  ];
  const evidenceData = [
    {label: 'Supported', value: Number(stats['supported_claims'] || 0), color: '#10b981'},
    {label: 'Contradicted', value: Number(stats['contradicted_claims'] || 0) + Number(stats['conflicting_claims'] || 0), color: '#ef4444'},
    {label: 'Missing', value: Number(stats['missing_evidence_claims'] || 0), color: '#f59e0b'},
  ];
  return (
    <>
      <CardHead title="Case outcome" meta={run?.supervisor_message || 'Investigation has not run'}/>
      <div className="score-grid">
        <div><strong>{pct(evidence?.confidence)}</strong><span>Evidence confidence</span></div>
        <div><strong>{Number(stats['conflicting_claims'] || 0) + Number(stats['contradicted_claims'] || 0)}</strong><span>Evidence conflicts</span></div>
        <div><strong>{Number(stats['missing_evidence_claims'] || 0)}</strong><span>Missing evidence</span></div>
        <div><strong>{VERIFICATION_STATUS_LABEL[run?.verification?.status || ''] || '—'}</strong><span>Verification</span></div>
      </div>
      {run && <div className="case-chart-grid">
        <div className="case-chart">
          <h3>Invoice allocation</h3>
          <ResponsiveContainer width="100%" height={210}>
            <BarChart data={financeData} margin={{top: 8, right: 8, left: 8, bottom: 0}}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e7edf5"/>
              <XAxis dataKey="label" tick={{fontSize: 10}}/>
              <YAxis tickFormatter={value => `₹${Math.round(Number(value) / 1000)}k`} tick={{fontSize: 10}}/>
              <Tooltip formatter={value => money(Number(value))}/>
              <Bar dataKey="value" radius={[5, 5, 0, 0]}>{financeData.map(item => <Cell key={item.label} fill={item.color}/>)}</Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="case-chart"><h3>Evidence health</h3><Donut values={evidenceData} centerLabel="claims"/></div>
      </div>}
      <h3 className="minor-title">Latest investigation</h3>
      {run
        ? <div className="event-list">{run.events.slice(-6).map(i => <div key={i.event_id}><i/><span><b>{AGENT_CHIP_LABEL[i.agent] || i.agent}</b>{i.message}</span></div>)}</div>
        : <Empty>Start an investigation to calculate the business outcome.</Empty>
      }
      <small className="muted">Route: {run?.route.join(' → ') || 'Not started'}</small>
    </>
  );
}

function EvidenceClaims({evidence}: {evidence: EvidenceFinding | null}) {
  const STATUS_LABEL: Record<string, string> = {
    supported: 'Supported', contradicted: 'Contradicted', conflicting: 'Conflicting',
    ambiguous: 'Needs clarification', missing_evidence: 'Missing evidence',
  };
  if (!evidence) return <Empty>Run the case investigation to build its evidence map.</Empty>;
  return (
    <>
      <CardHead title="Evidence analysis" meta={`${evidence.findings.length} claims cross-referenced`}/>
      <div className="claims">
        {evidence.findings.map(claim => (
          <details key={claim.claim_id} className={`claim-row ${claim.status}`}>
            <summary>
              <span>
                <span className={`badge status-${claim.status}`}>{STATUS_LABEL[claim.status] || translateStatus(claim.status)}</span>
                <b>{claim.claim}</b>
              </span>
              <span className="scores">Support {pct(claim.support_score)} · Contradiction {pct(claim.contradiction_score)}</span>
            </summary>
            <p>{claim.reasoning}</p>
            <div className="evidence-columns">
              <div>
                <h4>Supporting evidence</h4>
                {claim.supporting_evidence.map(link => <article key={link.evidence_id}><b>{link.document_name}</b><p>{link.extracted_text}</p><small>{link.evidence_id}</small></article>)}
                {!claim.supporting_evidence.length && <small>None linked</small>}
              </div>
              <div>
                <h4>Contradicting evidence</h4>
                {claim.contradicting_evidence.map(link => <article key={link.evidence_id}><b>{link.document_name}</b><p>{link.extracted_text}</p><small>{link.evidence_id}</small></article>)}
                {!claim.contradicting_evidence.length && <small>None linked</small>}
              </div>
            </div>
          </details>
        ))}
      </div>
    </>
  );
}

function VerificationPanel({finding}: {finding?: Verification}) {
  if (!finding) return <Empty>Verification has not run.</Empty>;
  const statusLabel = VERIFICATION_STATUS_LABEL[finding.status] || translateStatus(finding.status);
  const reviewLabel = finding.human_review_required ? 'Your review is required' : 'Checks completed automatically';
  const CONFLICT_LABELS: Record<string, string> = {
    missing_evidence: 'Supporting document is missing',
    conflict_unresolved: 'Conflicting information needs review',
    human_review_required: 'Your decision is needed',
    insufficient_evidence: 'More information is needed',
    ambiguous_payment: 'Payment could not be matched confidently',
    payment_mismatch: 'Payment records do not match',
    unsupported_deduction: 'Buyer deduction is not supported by evidence',
    verification_required: 'AI is checking conflicting information',
  };
  const translateConflict = (s: string) => {
    const lower = s.toLowerCase().replace(/\s+/g, '_');
    for (const [k, v] of Object.entries(CONFLICT_LABELS)) {if (lower.includes(k)) return v}
    return s;
  };
  return (
    <>
      <CardHead title="Verification results" meta="Independent checks on all evidence and calculations"/>
      <div className="callout">
        <StatusBadge value={finding.status}/>
        <b>{reviewLabel}</b>
      </div>
      {finding.unresolved_conflicts.map(i => <p className="finding" key={i}>⚠ {translateConflict(i)}</p>)}
      {finding.missing_evidence.map(i => <p className="finding finding-missing" key={i}>? {i}</p>)}
    </>
  );
}

function RecommendationPanel({recommendation}: {recommendation?: Recommendation}) {
  if (!recommendation) return <Empty>No recovery recommendation is available.</Empty>;
  const actionLabel = RECOVERY_ACTION_LABEL[recommendation.primary_action] || translateStatus(recommendation.primary_action);
  return (
    <>
      <CardHead title="Recommended next step" meta="All consequential actions require your approval before anything is sent"/>
      <div className="recommendation-box">
        <span className="rec-eyebrow">Recommended action</span>
        <h2>{actionLabel}</h2>
        <p>{recommendation.rationale}</p>
        <div className="confidence"><i style={{width: `${recommendation.confidence * 100}%`}}/></div>
        <small>{pct(recommendation.confidence)} confidence · Awaiting your approval</small>
        <div className="approval-actions">
          <button className="approve-btn">Approve</button>
          <button className="reject-btn">Reject</button>
          <button className="revise-btn">Request Changes</button>
        </div>
      </div>
    </>
  );
}

function SpecialistResultPanel({titleText, result}: {titleText: string; result?: StructuredAgentResult | null}) {
  if (!result) return <Empty>Run the investigation to generate this specialist analysis.</Empty>;
  return (
    <>
      <CardHead title={titleText} meta={result.summary}/>
      <div className="specialist-summary"><StatusBadge value={result.status}/><EvidencePill pctValue={Math.round(result.confidence * 100)}/><span>{result.requires_review ? 'Your review is required' : 'Checks completed automatically'}</span></div>
      <div className="score-grid specialist-stats">{Object.entries(result.statistics).slice(0, 4).map(([key, value]) => <div key={key}><strong>{key.includes('amount') || key.includes('outstanding') || key.includes('payments') || key.includes('credits') ? money(Number(value)) : String(value)}</strong><span>{translateStatus(key)}</span></div>)}</div>
      <div className="specialist-findings">{result.findings.map((finding, index) => <article key={`${finding.subject}-${index}`}><div><b>{title(finding.subject)}</b><StatusBadge value={finding.status}/></div><p>{finding.detail}</p><small>{pct(finding.confidence)} confidence{finding.evidence_ids.length ? ` · ${finding.evidence_ids.length} evidence link(s)` : ''}</small></article>)}</div>
      {result.warnings.map(warning => <p className="finding" key={warning}>⚠ {warning}</p>)}
    </>
  );
}

function DocumentsPanel({documents, result}: {documents: CaseDocument[]; result?: StructuredAgentResult | null}) {
  return (
    <>
      <CardHead title="Source documents" meta={`${documents.length} case-owned document${documents.length === 1 ? '' : 's'} used by the investigation`}/>
      <div className="document-list">{documents.map(document => {
        const finding = result?.findings.find(item => item.subject === document.name);
        return <article key={document.id}><span className="document-icon">DOC</span><div><b>{document.name}</b><p>{finding?.detail || 'Available to the investigation agents.'}</p><small>{document.size ? `${Math.max(1, Math.round(document.size / 1024))} KB` : 'Dataset source'}{finding ? ` · ${pct(finding.confidence)} confidence` : ''}</small></div><StatusBadge value={finding?.status || 'available'}/></article>;
      })}</div>
      {!documents.length && <Empty>No source documents are attached to this case.</Empty>}
    </>
  );
}

// ── Supervisor Cards ──────────────────────────────────────────────────────────

/** Full Investigation Summary Card — rendered when user asks to "investigate" */
function InvestigationSummaryCard({data, onAction}: {data: Structured; onAction: (text: string) => void}) {
  const checks = data.agent_checks || [];
  const fb = data.financial_breakdown || {};
  const invoice = Number(fb.invoice || 0);
  const paid = Number(fb.verified_payments || 0);
  const credits = Number(fb.valid_credits || fb.contractual_deductions || 0);
  const outstanding = Number(fb.outstanding || 0);
  const confidencePct = Math.round((data.confidence || 0) * 100);
  const recLabel = data.recommended_action ? (RECOVERY_ACTION_LABEL[data.recommended_action] || translateStatus(data.recommended_action)) : null;

  return (
    <div className="inv-card">
      <div className="inv-header">
        <span className="inv-status-icon">✓</span>
        <div>
          <h3>Investigation complete</h3>
          <p>All required checks finished.</p>
        </div>
      </div>

      {checks.length > 0 && (
        <div className="inv-chips">
          {checks.map(name => (
            <span key={name} className="inv-chip">
              <span className="inv-chip-check">✓</span>
              {AGENT_CHIP_LABEL[name] || name}
            </span>
          ))}
        </div>
      )}

      {(invoice > 0 || paid > 0 || outstanding > 0) && (
        <div className="inv-financials">
          <div className="inv-fin-row">
            <div className="inv-fin-cell">
              <span>Original invoice</span>
              <strong>{money(invoice)}</strong>
            </div>
            <div className="inv-fin-cell">
              <span>Payments received</span>
              <strong className="paid">{money(paid)}</strong>
            </div>
            {credits > 0 && (
              <div className="inv-fin-cell">
                <span>Valid credits</span>
                <strong>{money(credits)}</strong>
              </div>
            )}
            <div className="inv-fin-cell highlight">
              <span>Verified amount to recover</span>
              <strong className="recover">{money(outstanding)}</strong>
            </div>
          </div>
        </div>
      )}

      {recLabel && (
        <div className="inv-rec">
          <span className="inv-rec-label">Recommended next step</span>
          <p>{recLabel}</p>
          <small>Human approval required before any action is taken</small>
        </div>
      )}

      {confidencePct > 0 && (
        <div className="inv-confidence">
          <span>Confidence</span>
          <div className="inv-conf-bar"><i style={{width: `${confidencePct}%`}}/></div>
          <b>{confidencePct}%</b>
        </div>
      )}

      {data.answer && (
        <div className="inv-why">
          <span>Why</span>
          <p>{data.answer}</p>
        </div>
      )}

      <div className="inv-actions">
        {data.evidence.length > 0 && <button className="inv-action-btn" onClick={() => onAction('Show me the evidence')}>View Evidence</button>}
        <button className="inv-action-btn" onClick={() => onAction('Give me the full analysis')}>Full Analysis</button>
        {recLabel && <button className="inv-action-btn primary" onClick={() => onAction('What should I do next?')}>Review Recommendation</button>}
      </div>
    </div>
  );
}

/** Financial summary card — rendered for "how much is outstanding?" style questions */
function FinancialSummaryCard({data}: {data: Structured}) {
  const fb = data.financial_breakdown || {};
  const rows: {label: string; value: string; sub?: boolean; separator?: boolean}[] = [];
  if (fb.invoice) rows.push({label: 'Original invoice', value: money(fb.invoice)});
  if (fb.verified_payments) rows.push({label: 'Payments received', value: `−${money(fb.verified_payments)}`, sub: true});
  if (fb.valid_credits || fb.contractual_deductions) rows.push({label: 'Approved credits', value: `−${money(fb.valid_credits || fb.contractual_deductions)}`, sub: true});
  if (fb.outstanding) rows.push({label: 'Verified amount to recover', value: money(fb.outstanding), separator: true});

  if (rows.length === 0) return <p className="message-prose">{data.answer}</p>;

  return (
    <div className="fin-card">
      <div className="fin-header">
        <span>Verified amount to recover</span>
        <strong>{money(fb.outstanding)}</strong>
      </div>
      <div className="fin-breakdown">
        {rows.map((row, i) => (
          <div key={i} className={`fin-row ${row.sub ? 'sub' : ''} ${row.separator ? 'separator' : ''}`}>
            <span>{row.label}</span>
            <b>{row.value}</b>
          </div>
        ))}
      </div>
      {data.answer && <p className="fin-note">{data.answer}</p>}
    </div>
  );
}

/** Evidence summary card */
function EvidenceSummaryCard({data}: {data: Structured}) {
  return (
    <div className="ev-card">
      <div className="ev-header">
        <span>What supports this?</span>
        <span className="ev-strength">Evidence {pct(data.confidence)} confidence</span>
      </div>
      {data.evidence.length > 0 && (
        <div className="ev-items">
          {data.evidence.slice(0, 6).map(id => (
            <div key={id} className="ev-item">
              <span className="ev-check">✓</span>
              <span>{id}</span>
            </div>
          ))}
        </div>
      )}
      <p className="ev-body">{data.answer}</p>
    </div>
  );
}

/** Conflict summary card */
function ConflictSummaryCard({data}: {data: Structured}) {
  return (
    <div className="conflict-card">
      <div className="conflict-header">
        <span className="conflict-icon">⚠</span>
        <span>Issue found</span>
      </div>
      <p className="conflict-body">{data.answer}</p>
      {data.risks.length > 0 && (
        <div className="conflict-risks">
          {data.risks.map((r, i) => <p key={i} className="conflict-risk">• {r}</p>)}
        </div>
      )}
    </div>
  );
}

/** Recommendation card */
function RecommendationCard({data}: {data: Structured}) {
  const recLabel = data.recommended_action ? (RECOVERY_ACTION_LABEL[data.recommended_action] || translateStatus(data.recommended_action)) : null;
  return (
    <div className="rec-card">
      <div className="rec-header">
        <span>Recommended next step</span>
        {recLabel && <strong>{recLabel}</strong>}
      </div>
      <p className="rec-body">{data.answer}</p>
      {data.next_steps.length > 0 && (
        <div className="rec-steps">
          {data.next_steps.map((s, i) => <p key={i}>→ {s}</p>)}
        </div>
      )}
      <div className="rec-approval-note">
        <span>⚠ Human approval is required before any formal action is taken</span>
      </div>
      <div className="inv-actions">
        <button className="inv-action-btn primary">Review Draft</button>
      </div>
    </div>
  );
}

/** Dispatcher: picks the right card based on answer_type */
function SupervisorMessageRenderer({value, onAction}: {value: Structured; onAction: (text: string) => void}) {
  const type = value.answer_type || 'TEXT';
  const hasMeaningfulFinancials = Object.keys(value.financial_breakdown || {}).length > 0;

  if (type === 'INVESTIGATION_SUMMARY' && value.agent_checks && value.agent_checks.length > 0) {
    return <InvestigationSummaryCard data={value} onAction={onAction}/>;
  }
  if (type === 'FINANCIAL_SUMMARY' && hasMeaningfulFinancials) {
    return <FinancialSummaryCard data={value}/>;
  }
  if (type === 'EVIDENCE_SUMMARY') {
    return <EvidenceSummaryCard data={value}/>;
  }
  if (type === 'CONFLICT_SUMMARY') {
    return <ConflictSummaryCard data={value}/>;
  }
  if (type === 'RECOMMENDATION') {
    return <RecommendationCard data={value}/>;
  }
  // TEXT fallback — keep it simple
  return (
    <div className="text-response">
      <p className="message-prose">{value.answer}</p>
      {hasMeaningfulFinancials && (
        <div className="financial-breakdown">
          {Object.entries(value.financial_breakdown).map(([name, amount]) => (
            <div key={name}><span>{translateStatus(name)}</span><b>{money(amount)}</b></div>
          ))}
        </div>
      )}
      {value.next_steps.length > 0 && (
        <div className="response-section">
          <b>Next step</b>
          {value.next_steps.map(i => <p key={i}>{i}</p>)}
        </div>
      )}
      <small className="response-meta">Sources: {value.source_agents.map(translateStatus).join(', ')} · {pct(value.confidence)} confidence</small>
    </div>
  );
}

// ── Supervisor Page + Chat ─────────────────────────────────────────────────────
function SupervisorPage({cases}: {cases: CaseItem[]}) {
  const [caseId, setCaseId] = useState(cases[0]?.case_id || '');
  useEffect(() => {if (!caseId && cases[0]) setCaseId(cases[0].case_id)}, [cases, caseId]);
  return (
    <main className="content supervisor-page">
      <PageHead
        eyebrow="AI workspace"
        heading="AI Supervisor"
        sub="Ask direct case questions. The Supervisor gives you structured, evidence-backed answers."
        action={
          <select value={caseId} onChange={e => setCaseId(e.target.value)}>
            <option value="">Select case</option>
            {cases.map(i => <option value={i.case_id} key={i.case_id}>{i.customer || i.case_id} · {i.case_id}</option>)}
          </select>
        }
      />
      {caseId ? <SupervisorChat caseId={caseId} full/> : <Empty>Select a case to start a grounded conversation.</Empty>}
    </main>
  );
}

function SupervisorChat({caseId, full = false}: {caseId: string; full?: boolean}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    api<Message[]>(`/cases/${caseId}/supervisor/conversation`, {signal: controller.signal})
      .then(setMessages).catch(e => {if (e.name !== 'AbortError') setError(e.message)});
    return () => controller.abort();
  }, [caseId]);

  useEffect(() => {void endRef.current?.scrollIntoView({behavior: 'smooth'})}, [messages]);

  const send = async (text = question) => {
    if (!text.trim() || busy) return;
    setBusy(true); setQuestion('');
    try {
      const response = await api<{conversation: Message[]}>(`/cases/${caseId}/supervisor/chat`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({message: text.trim()}),
      });
      setMessages(response.conversation);
      setError('');
    } catch (e) {setError((e as Error).message); setQuestion(text)} finally {setBusy(false)}
  };

  const SUGGESTED = [
    'Investigate this case for me',
    'How much money is still outstanding?',
    'What evidence do we have?',
    'What should I do next?',
    'What is the recommended action?',
  ];

  return (
    <section className={`supervisor-workspace ${full ? 'full' : ''}`}>
      <aside className="prompt-panel">
        <h3>Suggested questions</h3>
        {SUGGESTED.map(text => (
          <button key={text} onClick={() => send(text)}>{text}<span>→</span></button>
        ))}
        <div className="guardrail">
          <b>Human-controlled</b>
          <p>The Supervisor can analyse and prepare. It cannot execute recovery actions — your approval is always required.</p>
        </div>
      </aside>
      <div className="chat-panel">
        <div className="chat-head">
          <span className="ai-mark">AI</span>
          <div>
            <b>Vasool Raja Supervisor</b>
            <small><i/>Grounded in case {caseId}</small>
          </div>
        </div>
        <div className="messages">
          {!messages.length && (
            <div className="welcome">
              <span className="ai-mark large">AI</span>
              <h2>How can I help with this receivable?</h2>
              <p>Ask me to investigate this case, explain the financials, show you the evidence, or recommend what to do next.</p>
            </div>
          )}
          {messages.map(m => (
            <div className={`message ${m.role}`} key={m.message_id}>
              <div className="message-label">{m.role === 'assistant' ? 'AI Supervisor' : 'You'}</div>
              {m.role === 'assistant' && m.structured_response
                ? <SupervisorMessageRenderer value={m.structured_response} onAction={text => send(text)}/>
                : <p className="message-prose">{m.content}</p>
              }
              {m.evidence_ids.length > 0 && (
                <div className="chips">
                  {m.evidence_ids.map(id => <button key={id}>{id}</button>)}
                </div>
              )}
            </div>
          ))}
          {busy && <div className="message assistant typing"><i/><i/><i/></div>}
          <div ref={endRef}/>
        </div>
        {error && <div className="alert error">{error}</div>}
        <form onSubmit={(e: FormEvent) => {e.preventDefault(); void send()}}>
          <textarea
            value={question}
            onChange={e => setQuestion(e.target.value)}
            onKeyDown={e => {if (e.key === 'Enter' && !e.shiftKey) {e.preventDefault(); void send()}}}
            placeholder="Ask a question about this case…"
          />
          <button disabled={!question.trim() || busy}>Send ↑</button>
          <small>Answers are evidence-grounded. Review before acting.</small>
        </form>
      </div>
    </section>
  );
}

// ── App root ──────────────────────────────────────────────────────────────────
function App() {
  const [page, setPage] = useState(window.location.hash.slice(1) || '/dashboard');
  const [cases, setCases] = useState<CaseItem[]>([]);
  const [refreshToken, setRefreshToken] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const change = () => setPage(window.location.hash.slice(1) || '/dashboard');
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const analysis = await api<DatasetAnalysis>('/demo/analyze', {method: 'POST'});
        if (!analysis.analysis_complete) throw new Error(`AI analysis completed ${analysis.completed_cases} of ${analysis.total_cases} cases. ${analysis.errors.join(' ')}`);
        const values = await api<CaseItem[]>('/cases');
        if (!cancelled) {setCases(values); setRefreshToken(v => v + 1)}
      } catch (e) {if (!cancelled) setError((e as Error).message)} finally {if (!cancelled) setLoading(false)}
    };
    void load();
    return () => {cancelled = true};
  }, []);

  const openCase = (id: string) => {window.location.hash = `/cases/${id}`; setPage(`/cases/${id}`)};
  const refreshCases = async () => {const values = await api<CaseItem[]>('/cases'); setCases(values); setRefreshToken(v => v + 1)};

  let view: React.ReactNode;
  if (loading) view = (
    <main className="content">
      <div className="loading">
        <b>AI is investigating all supplied cases…</b>
        <span>Document, payment, contract, evidence, verification, and recovery analysis will appear automatically.</span>
      </div>
    </main>
  );
  else if (error) view = <PageError text={error}/>;
  else if (page === '/dashboard') view = <Dashboard refreshToken={refreshToken} onOpenCase={openCase} onCaseCreated={refreshCases}/>;
  else if (page === '/cases') view = <AllCases cases={cases} onOpenCase={openCase}/>;
  else if (page.startsWith('/agents/')) view = <AgentPage agent={page.split('/')[2]}/>;
  else if (page === '/supervisor') view = <SupervisorPage cases={cases}/>;
  else if (page.startsWith('/cases/')) view = <CaseWorkspace caseId={decodeURIComponent(page.split('/')[2])} onRefresh={() => setRefreshToken(v => v + 1)}/>;
  else view = <Dashboard refreshToken={refreshToken} onOpenCase={openCase} onCaseCreated={refreshCases}/>;

  return <Shell page={page} setPage={setPage}>{view}</Shell>;
}

createRoot(document.getElementById('root')!).render(<App/>);
