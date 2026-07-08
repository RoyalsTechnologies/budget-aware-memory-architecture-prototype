import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Alert,
  Button,
  Card,
  Col,
  ConfigProvider,
  Layout,
  Row,
  Select,
  Space,
  Statistic,
  Table,
  Tag,
  Typography,
  theme,
  Tabs,
  Form,
  Input,
  Switch,
  InputNumber,
  Timeline,
  Collapse,
  Spin,
  Divider,
} from 'antd';
import {
  DashboardOutlined,
  ExperimentOutlined,
  FieldTimeOutlined,
  SafetyCertificateOutlined,
  PlayCircleOutlined,
  RobotOutlined,
  ThunderboltOutlined,
  CheckCircleOutlined,
  HistoryOutlined,
} from '@ant-design/icons';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import 'antd/dist/reset.css';
import './styles.css';

const { Header, Content } = Layout;
const { Title, Text, Paragraph } = Typography;
const API_BASE = import.meta.env.VITE_API_BASE || '';

async function fetchJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function pct(value) {
  return `${((Number(value) || 0) * 100).toFixed(1)}%`;
}

function num(value) {
  return Number(value || 0).toLocaleString(undefined, { maximumFractionDigits: 3 });
}

function architectureColor(name) {
  if (name === 'BA-HAM') return 'blue';
  if (name === 'BA-HAM Hybrid') return 'cyan';
  if (name === 'HiAgent') return 'purple';
  if (name === 'Agentic Plan Caching') return 'magenta';
  if (name === 'Retrieval-Augmented Memory') return 'orange';
  if (name === 'Summarization-Based Compression') return 'green';
  if (name === 'MAGMA') return 'volcano';
  if (name === 'Hybrid RAG') return 'gold';
  return 'default';
}

function AgentPlayground() {
  const [form] = Form.useForm();
  const [agentType, setAgentType] = useState('coding');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const codingExamples = [
    { label: 'Analyze local dashboard stack', value: 'Find how to run the BA-HAM dashboard locally and summarize the backend/frontend stack from project docs.' },
    { label: 'Locate CLI commands and keys', value: 'Locate the CLI command for empirical evaluation and list required API keys from source or docs.' },
    { label: 'Run unit tests', value: 'Run unit tests and report whether they pass.' },
  ];

  const forexExamples = [
    { label: 'Check OANDA summary', value: 'Check the OANDA practice account summary and report balance, currency, and open trade count.' },
    { label: 'Get current EUR/USD & GBP/USD prices', value: 'Get current EUR_USD and GBP_USD prices and summarize bid/ask spread.' },
    { label: 'Review open positions & trade risk', value: 'Review open positions and trades; recommend whether any risk limits appear breached (analysis only, no orders).' },
  ];

  const handleExampleSelect = (val) => {
    form.setFieldsValue({ goal: val });
  };

  const onFinish = async (values) => {
    setRunning(true);
    setResult(null);
    setError(null);
    try {
      const payload = {
        agent_type: agentType,
        goal: values.goal,
        architecture: values.architecture,
        budget_regime: values.budget_regime,
        max_steps: values.max_steps,
        model: values.model || null,
        allow_write: values.allow_write || false,
        verify_tests: values.verify_tests || false,
        allow_orders: values.allow_orders || false,
        max_units: values.max_units || 1000,
      };

      const res = await fetchJson('/api/agent/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      setResult(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="playground-container" style={{ marginTop: 16 }}>
      <Row gutter={[24, 24]}>
        <Col xs={24} lg={8}>
          <Card title={<Space><RobotOutlined /> Agent Configuration</Space>}>
            <Form
              form={form}
              layout="vertical"
              initialValues={{
                architecture: 'baham',
                budget_regime: 'balanced',
                max_steps: 10,
                model: 'llama-3.1-8b-instant',
                allow_write: false,
                verify_tests: false,
                allow_orders: false,
                max_units: 1000,
              }}
              onFinish={onFinish}
            >
              <Form.Item label="Agent Type" required>
                <Select
                  value={agentType}
                  onChange={(val) => {
                    setAgentType(val);
                    form.setFieldsValue({ goal: '' });
                  }}
                  options={[
                    { value: 'coding', label: 'Repository Coding Agent' },
                    { value: 'forex', label: 'OANDA Forex Agent' },
                  ]}
                />
              </Form.Item>

              <Form.Item label="Goal / Task Description" name="goal" rules={[{ required: true, message: 'Please enter a goal' }]}>
                <Input.TextArea rows={4} placeholder="Describe the task for the agent to execute..." />
              </Form.Item>

              <div style={{ marginBottom: 16 }}>
                <Text type="secondary" style={{ fontSize: 12, display: 'block', marginBottom: 4 }}>Quick Examples:</Text>
                <Space wrap size={[4, 4]}>
                  {(agentType === 'coding' ? codingExamples : forexExamples).map((ex, idx) => (
                    <Button key={idx} size="small" onClick={() => handleExampleSelect(ex.value)}>
                      {ex.label}
                    </Button>
                  ))}
                </Space>
              </div>

              <Form.Item label="Memory Architecture" name="architecture">
                <Select
                  options={[
                    { value: 'baham', label: 'BA-HAM (Budget-Aware Hierarchical)' },
                    { value: 'hiagent', label: 'HiAgent (Subgoal-Centered Working)' },
                    { value: 'agentic_plan_caching', label: 'Agentic Plan Caching (APC)' },
                  ]}
                />
              </Form.Item>

              <Form.Item label="Budget Regime" name="budget_regime">
                <Select
                  options={[
                    { value: 'strict', label: 'Strict (Low cost, aggressive pruning)' },
                    { value: 'balanced', label: 'Balanced (Optimized quality-cost)' },
                    { value: 'generous', label: 'Generous (High retention, maximum context)' },
                  ]}
                />
              </Form.Item>

              <Form.Item label="Max Steps" name="max_steps">
                <InputNumber min={1} max={20} style={{ width: '100%' }} />
              </Form.Item>

              <Form.Item label="LLM Model" name="model">
                <Input placeholder="llama-3.1-8b-instant" />
              </Form.Item>

              {agentType === 'coding' && (
                <Card size="small" title="Coding Settings" style={{ marginBottom: 16, background: '#f8fafc' }}>
                  <Form.Item name="allow_write" valuePropName="checked" label="Allow File Writes (edit_file / write_file)">
                    <Switch />
                  </Form.Item>
                  <Form.Item name="verify_tests" valuePropName="checked" label="Verify Unit Tests (run_tests)">
                    <Switch />
                  </Form.Item>
                </Card>
              )}

              {agentType === 'forex' && (
                <Card size="small" title="Forex Settings" style={{ marginBottom: 16, background: '#f8fafc' }}>
                  <Form.Item name="allow_orders" valuePropName="checked" label="Allow Live Orders (Disable Dry-Run)">
                    <Switch />
                  </Form.Item>
                  <Form.Item name="max_units" label="Max Units Per Order">
                    <InputNumber min={1} max={100000} style={{ width: '100%' }} />
                  </Form.Item>
                </Card>
              )}

              <Button type="primary" htmlType="submit" size="large" block loading={running} icon={<ThunderboltOutlined />}>
                {running ? 'Agent Executing...' : 'Initiate Agent Task'}
              </Button>
            </Form>
          </Card>
        </Col>

        <Col xs={24} lg={16}>
          {error && <Alert type="error" message="Execution Failed" description={error} showIcon className="mb" />}

          {running && (
            <Card style={{ textAlign: 'center', padding: '48px 0', background: '#f8fafc' }}>
              <Spin size="large" />
              <Title level={4} style={{ marginTop: 24 }}>Agent is Active</Title>
              <Paragraph style={{ maxWidth: 480, margin: '0 auto' }} type="secondary">
                The agent is autonomously reasoning, retrieving memories using the <strong>{form.getFieldValue('architecture')?.toUpperCase()}</strong> architecture, and executing tools in the workspace. This may take 10-30 seconds.
              </Paragraph>
            </Card>
          )}

          {!running && !result && !error && (
            <Card style={{ textAlign: 'center', padding: '48px 0', color: '#94a3b8', border: '2px dashed #e2e8f0' }}>
              <RobotOutlined style={{ fontSize: 48, marginBottom: 16 }} />
              <Title level={4} style={{ color: '#64748b' }}>Awaiting Task Initiation</Title>
              <Paragraph style={{ maxWidth: 400, margin: '0 auto' }}>
                Configure the agent on the left and click "Initiate Agent Task" to watch it solve tasks autonomously in real-time.
              </Paragraph>
            </Card>
          )}

          {result && (
            <>
              <Card
                title={
                  <Space>
                    <CheckCircleOutlined style={{ color: result.success ? '#16a34a' : '#dc2626' }} />
                    <Text strong>Execution Summary</Text>
                  </Space>
                }
                extra={<Tag color={result.success ? 'success' : 'error'}>{result.success ? 'SUCCESS' : 'FAILED'}</Tag>}
                className="mb"
              >
                <Row gutter={[16, 16]}>
                  <Col xs={12} sm={6}>
                    <Statistic title="Steps Taken" value={result.steps} />
                  </Col>
                  <Col xs={12} sm={6}>
                    <Statistic title="Token Cost" value={result.token_cost} formatter={num} />
                  </Col>
                  <Col xs={12} sm={6}>
                    <Statistic title="Architecture" value={result.architecture?.toUpperCase()} />
                  </Col>
                  <Col xs={12} sm={6}>
                    <Statistic title="Regime" value={result.budget_regime?.toUpperCase()} />
                  </Col>
                </Row>

                <Divider style={{ margin: '12px 0' }} />

                <Title level={5}>Final Answer</Title>
                <div style={{ background: '#f1f5f9', padding: 16, borderRadius: 8, fontFamily: 'monospace', whiteSpace: 'pre-wrap', maxHeight: 300, overflowY: 'auto' }}>
                  {result.final_answer}
                </div>

                {result.agent_type === 'coding' && result.extra && (
                  <>
                    <Divider style={{ margin: '12px 0' }} />
                    <Title level={5}>Coding Diagnostics</Title>
                    <Space size="large">
                      <Statistic title="Checks Passed" value={`${result.extra.checks_passed}/${result.extra.checks_total}`} />
                      {result.extra.tests_passed !== null && (
                        <Statistic title="Unit Tests" value={result.extra.tests_passed ? 'PASSED' : 'FAILED'} valueStyle={{ color: result.extra.tests_passed ? '#16a34a' : '#dc2626' }} />
                      )}
                      <Statistic title="Files Changed" value={result.extra.files_changed?.length || 0} />
                    </Space>
                    {result.extra.files_changed?.length > 0 && (
                      <div style={{ marginTop: 8 }}>
                        <Text strong>Modified Files:</Text>
                        <ul style={{ margin: '4px 0 0 0', paddingLeft: 20 }}>
                          {result.extra.files_changed.map((f, i) => <li key={i}><Text code>{f}</Text></li>)}
                        </ul>
                      </div>
                    )}
                  </>
                )}
              </Card>

              <Card title={<Space><HistoryOutlined /> Execution Trace (Step-by-Step logs)</Space>}>
                <Timeline
                  items={result.logs.map((log, idx) => ({
                    color: log.action === 'finish' ? 'green' : log.action === 'parse_error' ? 'red' : 'blue',
                    children: (
                      <div style={{ marginBottom: 16 }} key={idx}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <Text strong style={{ fontSize: 16 }}>Step {log.step}: {log.action?.toUpperCase()}</Text>
                          <Space>
                            <Tag color="default">{num(log.token_cost)} tokens</Tag>
                            <Tag color="default">{(log.latency_ms / 1000).toFixed(2)}s</Tag>
                          </Space>
                        </div>

                        {log.thought && (
                          <div style={{ margin: '8px 0', padding: '8px 12px', background: '#f8fafc', borderLeft: '4px solid #3b82f6', borderRadius: '0 8px 8px 0' }}>
                            <Text italic style={{ color: '#475569' }}>" {log.thought} "</Text>
                          </div>
                        )}

                        {log.args && Object.keys(log.args).length > 0 && (
                          <div style={{ margin: '4px 0' }}>
                            <Text type="secondary" style={{ fontSize: 12 }}>Arguments: </Text>
                            <Text code style={{ fontSize: 11 }}>{JSON.stringify(log.args)}</Text>
                          </div>
                        )}

                        {log.observation && (
                          <Collapse size="small" style={{ marginTop: 8 }}>
                            <Collapse.Panel header={<Text type="secondary">Observation Output ({log.observation.length} chars)</Text>} key="1">
                              <pre style={{ margin: 0, padding: 8, background: '#0f172a', color: '#f8fafc', borderRadius: 4, fontSize: 12, overflowX: 'auto', maxHeight: 250 }}>
                                {log.observation}
                              </pre>
                            </Collapse.Panel>
                          </Collapse>
                        )}
                      </div>
                    )
                  }))}
                />
              </Card>
            </>
          )}
        </Col>
      </Row>
    </div>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [runs, setRuns] = useState([]);
  const [evidenceMode, setEvidenceMode] = useState('real_world_empirical');
  const [run, setRun] = useState(null);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [reproducing, setReproducing] = useState(null);
  const [selectedArchitecture, setSelectedArchitecture] = useState('hiagent');
  const [lastReproduction, setLastReproduction] = useState(null);
  const [selectedCompareArchitectures, setSelectedCompareArchitectures] = useState(['hiagent', 'agentic_plan_caching', 'baham']);
  const [comparing, setComparing] = useState(false);
  const [lastComparison, setLastComparison] = useState(null);

  useEffect(() => {
    fetchJson('/api/runs')
      .then((items) => {
        setRuns(items);
        const empirical = items.filter((r) => r.evidence_type === 'real_world_empirical');
        const preferredEmpirical =
          empirical.find((r) => r.name === 'empirical_repo20_groq_llama31_8b') ||
          empirical[0];
        const preferredSynthetic =
          items.find((r) => r.name === 'paper_aligned_hiagent_apc_check') ||
          items.find((r) => r.name === 'hiagent_plan_cache_check') ||
          items.find((r) => r.name === 'publication_hybrid_external_ablations_seed10') ||
          items.find((r) => r.name === 'publication_hybrid_external_seed10') ||
          items.find((r) => r.name === 'correctness_long') ||
          items[0];
        setRun((preferredEmpirical || preferredSynthetic)?.name || null);
      })
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!run) return;
    fetchJson(`/api/results/${run}`)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [run]);

  const filteredRuns = useMemo(
    () => runs.filter((r) => r.evidence_type === evidenceMode),
    [runs, evidenceMode]
  );

  useEffect(() => {
    if (!runs.length) return;
    const current = runs.find((r) => r.name === run);
    if (current?.evidence_type === evidenceMode) return;
    const candidates = runs.filter((r) => r.evidence_type === evidenceMode);
    const preferred =
      candidates.find((r) => r.name === 'empirical_repo20_groq_llama31_8b') ||
      candidates.find((r) => r.name === 'paper_aligned_hiagent_apc_check') ||
      candidates.find((r) => r.name === 'hiagent_plan_cache_check') ||
      candidates.find((r) => r.name === 'publication_hybrid_external_ablations_seed10') ||
      candidates.find((r) => r.name === 'correctness_long') ||
      candidates[0];
    setRun(preferred?.name || null);
  }, [evidenceMode, runs, run]);

  const taskRows = useMemo(() => data?.rows || [], [data]);


  async function reproduceArchitecture(architecture = selectedArchitecture) {
    setError(null);
    setLastReproduction(null);
    setReproducing(architecture);
    try {
      const result = await fetchJson(`/api/reproduce/${architecture}?seeds=1`, { method: 'POST' });
      const refreshedRuns = await fetchJson('/api/runs');
      setRuns(refreshedRuns);
      setEvidenceMode('synthetic_pilot');
      setLastReproduction(result);
      setRun(result.run);
    } catch (e) {
      setError(e.message);
    } finally {
      setReproducing(null);
    }
  }


  async function compareArchitectures() {
    setError(null);
    setLastComparison(null);
    if (!selectedCompareArchitectures.length) {
      setError('Select at least one architecture to compare.');
      return;
    }
    setComparing(true);
    try {
      const query = selectedCompareArchitectures.join(',');
      const result = await fetchJson(`/api/compare?architectures=${encodeURIComponent(query)}&seeds=1`, { method: 'POST' });
      const refreshedRuns = await fetchJson('/api/runs');
      setRuns(refreshedRuns);
      setEvidenceMode('synthetic_pilot');
      setLastComparison(result);
      setRun(result.run);
    } catch (e) {
      setError(e.message);
    } finally {
      setComparing(false);
    }
  }

  const evidenceMessage = data?.evidence_type === 'real_world_empirical'
    ? {
        type: 'success',
        message: 'Real-world empirical proof run',
        description: 'This view uses real model API calls, externally auditable source documents, raw prompt/response logs, a manifest, measured token usage where provided by the API, and fixed task files. Treat this as empirical evidence, while still noting the current sample size and repository-document scope.'
      }
    : {
        type: 'info',
        message: 'Synthetic pilot results — not real-world empirical proof',
        description: 'This view uses deterministic prototype simulation. Keep it for debugging, ablations, and cheap sensitivity checks, but do not report these values as real-world empirical evidence.'
      };

  const architectureColumns = [
    { title: 'Architecture', dataIndex: 'architecture', render: (v) => <Tag color={architectureColor(v)}>{v}</Tag> },
    { title: 'Runs', dataIndex: 'runs', align: 'right' },
    { title: 'Success', dataIndex: 'mean_success', align: 'right', render: pct },
    { title: 'Delayed Recall', dataIndex: 'mean_delayed_recall_success', align: 'right', render: pct },
    { title: 'Mean Cost', dataIndex: 'mean_cost', align: 'right', render: num },
    { title: 'Robustness', dataIndex: 'mean_robustness', align: 'right', render: pct },
    { title: 'Cost-Normalized', dataIndex: 'mean_cost_normalized_success', align: 'right', render: (v) => Number(v).toFixed(6) },
  ];

  const runColumns = [
    { title: 'Task', dataIndex: 'task_id', width: 250 },
    { title: 'Architecture', dataIndex: 'architecture', render: (v) => <Tag color={architectureColor(v)}>{v}</Tag> },
    { title: 'Budget', dataIndex: 'budget_regime', render: (v) => <Tag>{v}</Tag> },
    { title: 'Stress', dataIndex: 'stress' },
    { title: 'Steps', dataIndex: 'horizon_steps', align: 'right' },
    { title: 'Recall Gap', dataIndex: 'delayed_recall_gap', align: 'right' },
    { title: 'Success', dataIndex: 'success', align: 'right', render: pct },
    { title: 'Delayed Recall', dataIndex: 'delayed_recall_success', align: 'right', render: pct },
    { title: 'Cost', dataIndex: 'token_cost', align: 'right', render: num },
    { title: 'CNS', dataIndex: 'cost_normalized_success', align: 'right', render: (v) => Number(v).toFixed(6) },
  ];

  return (
    <ConfigProvider theme={{ algorithm: theme.defaultAlgorithm, token: { colorPrimary: '#1d4ed8', borderRadius: 12 } }}>
      <Layout className="page">
        <Header className="header">
          <div>
            <Title level={3} className="headerTitle"><DashboardOutlined /> BA-HAM Results Dashboard & Playground</Title>
            <Text className="headerText">SOTA vs. BA-HAM Benchmark: Evaluating SOTA Baselines (HiAgent, Agentic Plan Caching) against BA-HAM</Text>
          </div>
          {activeTab === 'dashboard' && (
            <Space>
              <Select
                style={{ width: 250 }}
                value={evidenceMode}
                onChange={setEvidenceMode}
                options={[
                  { value: 'real_world_empirical', label: 'Real-world empirical proof' },
                  { value: 'synthetic_pilot', label: 'Synthetic piloting' },
                ]}
                placeholder="Select evidence type"
              />
              <Select
                className="runSelect"
                value={run}
                onChange={setRun}
                options={filteredRuns.map((r) => ({ value: r.name, label: `${r.name} (${r.rows} rows)` }))}
                placeholder="Select experiment run"
              />
            </Space>
          )}
        </Header>
        <Content className="content">
          <Tabs
            activeKey={activeTab}
            onChange={setActiveTab}
            items={[
              {
                key: 'dashboard',
                label: (
                  <span>
                    <DashboardOutlined />
                    Dashboard
                  </span>
                ),
                children: (
                  <>
                    {error && <Alert type="error" message="Dashboard error" description={error} showIcon className="mb" />}
                    {data && (
                      <>
                        <Row gutter={[16, 16]} className="mb">
                          <Col xs={24} sm={12} lg={6}>
                            <Card><Statistic title="Experiment Rows" value={data.summary.row_count} prefix={<ExperimentOutlined />} /></Card>
                          </Col>
                          <Col xs={24} sm={12} lg={6}>
                            <Card><Statistic title="Max Horizon Steps" value={data.summary.max_horizon_steps} prefix={<FieldTimeOutlined />} /></Card>
                          </Col>
                          <Col xs={24} sm={12} lg={6}>
                            <Card><Statistic title="Mean Success" value={data.summary.mean_success * 100} precision={1} suffix="%" /></Card>
                          </Col>
                          <Col xs={24} sm={12} lg={6}>
                            <Card><Statistic title="Delayed Recall" value={data.summary.mean_delayed_recall_success * 100} precision={1} suffix="%" prefix={<SafetyCertificateOutlined />} /></Card>
                          </Col>
                        </Row>

                        <Alert
                          type={evidenceMessage.type}
                          showIcon
                          className="mb"
                          message={evidenceMessage.message}
                          description={evidenceMessage.description}
                        />

                        <Row gutter={[16, 16]} className="mb">
                          <Col xs={24} lg={12}>
                            <Card title="Reproduce one architecture">
                              <Paragraph type="secondary">
                                Choose one architecture and run an isolated reproduction.
                              </Paragraph>
                              <Space wrap>
                                <Select
                                  style={{ width: 280 }}
                                  value={selectedArchitecture}
                                  onChange={setSelectedArchitecture}
                                  options={[
                                    { value: 'hiagent', label: 'HiAgent' },
                                    { value: 'agentic_plan_caching', label: 'Agentic Plan Caching' },
                                    { value: 'baham', label: 'BA-HAM' },
                                  ]}
                                />
                                <Button type="primary" loading={Boolean(reproducing)} onClick={() => reproduceArchitecture()}>
                                  Reproduce selected
                                </Button>
                              </Space>
                              {lastReproduction && (
                                <Alert
                                  type="success"
                                  showIcon
                                  className="mt"
                                  message={`Reproduced ${lastReproduction.architecture}`}
                                  description={`Run ${lastReproduction.run}: ${lastReproduction.rows} rows. Mean success ${pct(lastReproduction.summary.mean_success)}, delayed recall ${pct(lastReproduction.summary.mean_delayed_recall_success)}, mean cost ${num(lastReproduction.summary.mean_cost)}, cost-normalized success ${Number(lastReproduction.summary.mean_cost_normalized_success).toFixed(6)}.`}
                                />
                              )}
                            </Card>
                          </Col>
                          <Col xs={24} lg={12}>
                            <Card title="Compare selected architectures">
                              <Paragraph type="secondary">
                                Select HiAgent, Agentic Plan Caching, and/or BA-HAM, then run them side-by-side on the same tasks and budgets.
                              </Paragraph>
                              <Space wrap>
                                <Select
                                  mode="multiple"
                                  style={{ minWidth: 360 }}
                                  value={selectedCompareArchitectures}
                                  onChange={setSelectedCompareArchitectures}
                                  options={[
                                    { value: 'hiagent', label: 'HiAgent' },
                                    { value: 'agentic_plan_caching', label: 'Agentic Plan Caching' },
                                    { value: 'baham', label: 'BA-HAM' },
                                  ]}
                                />
                                <Button type="primary" loading={comparing} onClick={compareArchitectures}>
                                  Compare selected
                                </Button>
                              </Space>
                              {lastComparison && (
                                <Alert
                                  type="success"
                                  showIcon
                                  className="mt"
                                  message={`Compared ${lastComparison.architectures.join(' vs ')}`}
                                  description={`Run ${lastComparison.run}: ${lastComparison.rows} rows. The charts and tables below now show the selected architectures side-by-side.`}
                                />
                              )}
                            </Card>
                          </Col>
                        </Row>

                        <Row gutter={[16, 16]} className="mb">
                          <Col xs={24} xl={12}>
                            <Card title="Quality-Cost Tradeoff by Architecture">
                              <ResponsiveContainer width="100%" height={320}>
                                <BarChart data={data.by_architecture}>
                                  <CartesianGrid strokeDasharray="3 3" />
                                  <XAxis dataKey="architecture" angle={-20} textAnchor="end" height={80} />
                                  <YAxis />
                                  <Tooltip />
                                  <Legend />
                                  <Bar dataKey="mean_success" name="Success" fill="#2563eb" />
                                  <Bar dataKey="mean_cost_normalized_success" name="Cost-Normalized Success" fill="#16a34a" />
                                </BarChart>
                              </ResponsiveContainer>
                            </Card>
                          </Col>
                          <Col xs={24} xl={12}>
                            <Card title={data.evidence_type === 'real_world_empirical' ? 'Delayed Recall by Architecture' : 'Long-Horizon Delayed Recall'}>
                              <Paragraph type="secondary">
                                {data.evidence_type === 'real_world_empirical'
                                  ? 'Real-world empirical tasks measure whether the delayed target fact was recovered from source documents; these runs are not long-horizon simulations.'
                                  : 'Synthetic pilot tasks include long-horizon stress scenarios for delayed recall under memory pressure.'}
                              </Paragraph>
                              <ResponsiveContainer width="100%" height={300}>
                                <LineChart data={data.evidence_type === 'real_world_empirical' ? data.by_architecture : data.long_horizon_by_architecture}>
                                  <CartesianGrid strokeDasharray="3 3" />
                                  <XAxis dataKey="architecture" angle={-20} textAnchor="end" height={80} />
                                  <YAxis domain={[0, 1]} />
                                  <Tooltip formatter={(v) => pct(v)} />
                                  <Legend />
                                  <Line type="monotone" dataKey="mean_delayed_recall_success" name="Delayed Recall" stroke="#7c3aed" strokeWidth={3} />
                                  <Line type="monotone" dataKey="mean_success" name="Success" stroke="#0f766e" strokeWidth={3} />
                                </LineChart>
                              </ResponsiveContainer>
                            </Card>
                          </Col>
                        </Row>

                        <Card title="Architecture Summary" className="mb">
                          <Table
                            rowKey="architecture"
                            dataSource={data.by_architecture}
                            columns={architectureColumns}
                            pagination={false}
                            size="middle"
                          />
                        </Card>

                        <Card title="Run-Level Results">
                          <Paragraph type="secondary">
                            Filter/sort this table for Chapter Five evidence tables comparing SOTA baselines (HiAgent, Agentic Plan Caching) against BA-HAM. Synthetic pilot runs include budget regimes and stress conditions; real-world empirical runs include real model outputs and raw logs.
                          </Paragraph>
                          <Table
                            rowKey={(r) => `${r.task_id}-${r.budget_regime}-${r.architecture}`}
                            dataSource={taskRows}
                            columns={runColumns}
                            pagination={{ pageSize: 12 }}
                            scroll={{ x: 1300 }}
                            size="small"
                          />
                        </Card>
                      </>
                    )}
                  </>
                )
              },
              {
                key: 'playground',
                label: (
                  <span>
                    <PlayCircleOutlined />
                    Agent Playground
                  </span>
                ),
                children: <AgentPlayground />
              }
            ]}
          />
        </Content>
      </Layout>
    </ConfigProvider>
  );
}

createRoot(document.getElementById('root')).render(<App />);
