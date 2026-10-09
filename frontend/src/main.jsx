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
  Empty,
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
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ReferenceLine,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import 'antd/dist/reset.css';
import './styles.css';

const { Header, Content } = Layout;
const { Title, Text, Paragraph } = Typography;
const API_BASE = import.meta.env.VITE_API_BASE || '';

async function fetchJson(path, options = {}, { retries = 1 } = {}) {
  const url = `${API_BASE}${path}`;
  let lastError;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetch(url, options);
  if (!res.ok) {
    const text = await res.text();
    try {
      const err = JSON.parse(text);
          throw new Error(err.detail || text || `HTTP ${res.status}`);
    } catch (parseError) {
      if (parseError instanceof Error && parseError.message !== text) {
        throw parseError;
      }
          throw new Error(text || `HTTP ${res.status}`);
        }
      }
      return await res.json();
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
      // Brief retry for transient "Failed to fetch" during API restarts.
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
        continue;
      }
    }
  }
  throw lastError || new Error('Failed to fetch');
}

function pct(value) {
  return `${((Number(value) || 0) * 100).toFixed(1)}%`;
}

function num(value) {
  return Number(value || 0).toLocaleString(undefined, { maximumFractionDigits: 3 });
}

function AgentPlayground({ onRecorded }) {
  const [form] = Form.useForm();
  const [agentType, setAgentType] = useState('coding');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [buildTemplates, setBuildTemplates] = useState(['minimal_python']);
  const [forexTasks, setForexTasks] = useState([]);
  const [forexLongHorizonMaxSteps, setForexLongHorizonMaxSteps] = useState(200);
  const [batchLabel, setBatchLabel] = useState(null);
  const [selectedForexTask, setSelectedForexTask] = useState(null);

  useEffect(() => {
    fetchJson('/api/agent/defaults')
      .then((defaults) => {
        if (defaults.model) {
          form.setFieldsValue({ model: defaults.model });
        }
        if (Array.isArray(defaults.build_templates) && defaults.build_templates.length) {
          setBuildTemplates(defaults.build_templates);
        }
        if (defaults.forex_long_horizon_max_steps) {
          setForexLongHorizonMaxSteps(defaults.forex_long_horizon_max_steps);
        }
      })
      .catch(() => {});
    fetchJson('/api/forex-tasks')
      .then((tasks) => setForexTasks(Array.isArray(tasks) ? tasks : []))
      .catch(() => setForexTasks([]));
  }, [form]);

  const codingExamples = [
    { label: 'Build fully functional app (React + Django + Docker)', value: "Build a fully functional todo web application called 'mydailywork' using a Django REST backend and a React frontend, containerized with Docker. Inspect the pre-seeded scaffold, ensure the /api/todos/ CRUD API works, the React UI can add/toggle/delete todos, run the backend tests with 'python manage.py test' and the frontend 'npm run build', and validate 'docker compose config'. Report files, commands run, and results.", template: 'react_django', appName: 'mydailywork', allowWrite: true, verifyTests: false, maxSteps: 300 },
    { label: 'Build todo CLI app', value: 'Build a Python CLI todo application under app/ with argparse subcommands add, list, and done. Persist todos to todos.json and add tests/test_todo.py.', template: 'minimal_python', appName: 'todo_cli', allowWrite: true, verifyTests: true, maxSteps: 120 },
    { label: 'Build calculator library', value: 'Build app/calc.py with add, subtract, multiply, and divide functions plus tests/test_calc.py covering zero-division.', template: 'minimal_python', appName: 'calc_lib', allowWrite: true, verifyTests: true, maxSteps: 100 },
    { label: 'Build notes store', value: 'Build app/notes.py with create_note, list_notes, and get_note backed by notes.json, plus tests/test_notes.py.', template: 'minimal_python', appName: 'notes_store', allowWrite: true, verifyTests: true, maxSteps: 120 },
  ];

  const forexTaskLabel = (task) => {
    const labels = {
      t01_market_observation: 'T1 Market Observation',
      t02_trade_evaluation: 'T2 Trade Evaluation',
      t03_position_opening: 'T3 Position Opening',
      t04_position_monitoring: 'T4 Position Monitoring',
      t05_position_closing: 'T5 Position Closing',
      t06_exposure_check: 'T6 Exposure Check',
      t07_risk_validation: 'T7 Risk Validation',
      t08_stop_loss_management: 'T8 Stop-Loss Management',
      t09_strategy_selection: 'T9 Strategy Selection',
      t10_hedge_management: 'T10 Hedge Management',
      t11_policy_update: 'T11 Policy Update',
      t12_event_handling: 'T12 Event Handling',
      t13_conditional_instruction: 'T13 Conditional Instruction',
      t14_rebalancing: 'T14 Rebalancing',
      t15_preference_compliance: 'T15 Preference Compliance',
      t16_conflict_resolution: 'T16 Conflict Resolution',
      t17_portfolio_summary: 'T17 Portfolio Summary',
      t18_audit_explanation: 'T18 Audit Explanation',
    };
    return labels[task.task_id] || task.task_id;
  };

  const handleForexTaskSelect = (task) => {
    setSelectedForexTask(task.task_id);
    form.setFieldsValue({
      goal: task.goal,
      task_id: task.task_id,
      max_steps: task.max_steps || forexLongHorizonMaxSteps,
      long_horizon: task.long_horizon !== false,
      allow_orders: task.allow_orders || false,
      max_units: task.max_units || 1,
      success_checks_text: (task.success_checks || []).join(', '),
      early_checks_text: (task.early_checks || []).join(', '),
      experiment: task.task_id,
    });
  };

  const handleAllTasksSelect = () => {
    setSelectedForexTask('all');
    form.setFieldsValue({
      goal: 'Run all Portfolio Manager tasks T1–T18 as one run. Each task keeps its own checks and step ceiling. The suite records one metric row as experiment T1_T18.',
      task_id: 'T1_T18',
      experiment: 'T1_T18',
      long_horizon: true,
      allow_orders: false,
      max_units: 1,
      success_checks_text: '',
      early_checks_text: '',
    });
  };

  const handleExampleSelect = (ex) => {
    if (typeof ex === 'string') {
      form.setFieldsValue({ goal: ex, task_id: null });
      return;
    }
    const patch = { goal: ex.value, task_id: ex.taskId || null };
    if (ex.template) patch.build_template = ex.template;
    if (ex.appName) patch.app_name = ex.appName;
    if (ex.allowWrite !== undefined) patch.allow_write = ex.allowWrite;
    if (ex.verifyTests !== undefined) patch.verify_tests = ex.verifyTests;
    if (ex.maxSteps) patch.max_steps = ex.maxSteps;
    if (ex.allowOrders !== undefined) patch.allow_orders = ex.allowOrders;
    if (ex.maxUnits) patch.max_units = ex.maxUnits;
    if (ex.longHorizon !== undefined) patch.long_horizon = ex.longHorizon;
    if (ex.successChecks) patch.success_checks_text = ex.successChecks.join(', ');
    if (ex.earlyChecks) patch.early_checks_text = ex.earlyChecks.join(', ');
    form.setFieldsValue(patch);
  };

  const agentPayload = (values, task) => ({
    agent_type: agentType,
    goal: task ? task.goal : values.goal,
    architecture: values.architecture,
    budget_regime: values.budget_regime,
    max_steps: task ? (task.max_steps || values.max_steps) : values.max_steps,
    orchestrator: values.orchestrator || 'langgraph',
    model: values.model || null,
    allow_write: values.allow_write || false,
    verify_tests: values.verify_tests || false,
    build_template: values.build_template || null,
    app_name: values.app_name || null,
    record: true,
    experiment: task ? 'T1_T18' : (values.experiment || null),
    success_checks: task
      ? (task.success_checks || [])
      : (values.success_checks_text || '').split(',').map((s) => s.trim()).filter(Boolean),
    early_checks: task
      ? (task.early_checks || [])
      : (values.early_checks_text || '').split(',').map((s) => s.trim()).filter(Boolean),
    task_id: task ? task.task_id : (values.task_id || null),
    long_horizon: task ? task.long_horizon !== false : (values.long_horizon || false),
    allow_orders: task ? Boolean(task.allow_orders) : (values.allow_orders || false),
    max_units: task ? (task.max_units || 1) : (values.max_units || 1000),
  });

  const onFinish = async (values) => {
    if (selectedForexTask === 'all') {
      await runAllForexTasks();
      return;
    }
    setRunning(true);
    setResult(null);
    setError(null);
    setBatchLabel(null);
    try {
      const res = await fetchJson('/api/agent/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(agentPayload(values)),
      });
      setResult(res);
      if (onRecorded) {
        onRecorded(agentType, res?.extra?.experiment_base, res?.architecture);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  };

  const runAllForexTasks = async () => {
    let values;
    try {
      await form.validateFields(['architecture', 'budget_regime', 'max_steps']);
      values = form.getFieldsValue();
    } catch {
      return;
    }
    if (!forexTasks.length) return;
    setRunning(true);
    setResult(null);
    setError(null);
    setBatchLabel(`T1–T18 (0 of ${forexTasks.length})`);
    try {
      const res = await fetch(`${API_BASE}/api/forex-suite`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          architecture: values.architecture,
          budget_regime: values.budget_regime,
          model: values.model || null,
          orchestrator: values.orchestrator || 'langgraph',
          experiment: 'T1_T18',
          record: true,
        }),
      });
      if (!res.ok) {
        const text = await res.text();
        let message = text || `HTTP ${res.status}`;
        try {
          const err = JSON.parse(text);
          message = err.detail || message;
        } catch {
          /* keep the response text */
        }
        throw new Error(typeof message === 'string' ? message : JSON.stringify(message));
      }
      const reader = res.body?.getReader();
      if (!reader) throw new Error('The suite run did not return a result stream');
      const decoder = new TextDecoder();
      let buffer = '';
      let finalResult = null;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.event === 'task' && event.status === 'running') {
            const task = forexTasks.find((item) => item.task_id === event.task_id);
            const label = task ? forexTaskLabel(task) : (event.tag || event.task_id);
            setBatchLabel(`${label} (${event.index} of ${event.task_count})`);
          }
          if (event.event === 'result') finalResult = event.result;
        }
      }
      if (buffer.trim()) {
        const event = JSON.parse(buffer);
        if (event.event === 'result') finalResult = event.result;
      }
      if (!finalResult) throw new Error('The suite finished without a metric summary');
      setResult(finalResult);
      if (onRecorded) {
        onRecorded(agentType, finalResult?.extra?.experiment_base, finalResult?.architecture_key || values.architecture);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setRunning(false);
      setBatchLabel(null);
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
                max_steps: 80,
                orchestrator: 'langgraph',
                model: 'llama3.2:1b',
                allow_write: true,
                verify_tests: true,
                build_template: 'minimal_python',
                app_name: 'app',
                experiment: 'experiment',
                success_checks_text: '',
                early_checks_text: '',
                task_id: null,
                long_horizon: false,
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
                    setSelectedForexTask(null);
                    form.setFieldsValue({
                      goal: '',
                      experiment: 'experiment',
                      task_id: null,
                      long_horizon: val === 'forex',
                      max_steps: val === 'forex' ? forexLongHorizonMaxSteps : 80,
                      success_checks_text: '',
                      early_checks_text: '',
                    });
                  }}
                  options={[
                    { value: 'coding', label: 'Application-Building Agent' },
                    { value: 'forex', label: 'Portfolio Manager (MetaTrader 5)' },
                  ]}
                />
              </Form.Item>

              <Form.Item label="Goal / Task Description" name="goal" rules={[{ required: true, message: 'Please enter a goal' }]}>
                <Input.TextArea rows={4} placeholder="Describe the task for the agent to execute..." />
              </Form.Item>

              {agentType === 'forex' && forexTasks.length > 0 && (
                <div style={{ marginBottom: 16 }}>
                  <Text type="secondary" style={{ fontSize: 12, display: 'block', marginBottom: 4 }}>
                    Portfolio manager tasks ({forexTasks.length}):
                  </Text>
                  <Space wrap size={[4, 4]}>
                    <Button
                      size="small"
                      type={selectedForexTask === 'all' ? 'primary' : 'default'}
                      onClick={handleAllTasksSelect}
                    >
                      All tasks
                    </Button>
                    {forexTasks.map((task) => (
                      <Button
                        key={task.task_id}
                        size="small"
                        type={selectedForexTask === task.task_id ? 'primary' : 'default'}
                        onClick={() => handleForexTaskSelect(task)}
                      >
                        {forexTaskLabel(task)}
                      </Button>
                    ))}
                  </Space>
                </div>
              )}

              {agentType === 'coding' && (
                <div style={{ marginBottom: 16 }}>
                  <Text type="secondary" style={{ fontSize: 12, display: 'block', marginBottom: 4 }}>
                    Quick examples:
                  </Text>
                  <Space wrap size={[4, 4]}>
                    {codingExamples.map((ex, idx) => (
                      <Button key={idx} size="small" onClick={() => handleExampleSelect(ex)}>
                        {ex.label}
                      </Button>
                    ))}
                  </Space>
                </div>
              )}

              <Form.Item name="task_id" hidden>
                <Input />
              </Form.Item>

              <Form.Item label="Memory Architecture" name="architecture">
                <Select
                  options={[
                    { value: 'baham', label: 'BA-HAM (learned controller)' },
                    { value: 'Budgeted Retrieval', label: 'Budgeted Retrieval (top-k under budget)' },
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

              <Form.Item
                label="Step Horizon (safety ceiling)"
                name="max_steps"
                tooltip="Maximum steps before the run stops. The agent finishes early when the goal is complete. Multi-phase forex tasks typically use 200; quick demos use 8–30."
              >
                <InputNumber min={1} max={2000} style={{ width: '100%' }} />
              </Form.Item>

              <Form.Item
                label="Orchestrator"
                name="orchestrator"
                tooltip="LangGraph is the primary retrieve -> llm -> tool -> write-memory loop; legacy is a linear fallback."
              >
                <Select
                  options={[
                    { value: 'langgraph', label: 'LangGraph (state-machine loop)' },
                    { value: 'legacy', label: 'Legacy (linear loop)' },
                  ]}
                />
              </Form.Item>

              <Form.Item label="LLM Model" name="model">
                <Input placeholder="llama3.2:1b" />
              </Form.Item>

              {agentType === 'coding' && (
                <Card size="small" title="Coding Settings" style={{ marginBottom: 16, background: '#f8fafc' }}>
                  <Form.Item
                    name="build_template"
                    label="Build Template (scaffold seeded into the workspace)"
                    tooltip="App-building runs start from this scaffold in an isolated workspace under outputs/playground_builds. react_django is a working full-stack todo baseline; minimal_python is a bare Python package."
                  >
                    <Select
                      options={buildTemplates.map((t) => ({
                        value: t,
                        label:
                          t === 'react_django'
                            ? 'react_django (React + Django + Docker full-stack)'
                            : t === 'minimal_python'
                            ? 'minimal_python (bare Python package)'
                            : t,
                      }))}
                    />
                  </Form.Item>
                  <Form.Item
                    name="app_name"
                    label="App Name (workspace folder)"
                    tooltip="The application is built at outputs/playground_builds/<app_name>."
                  >
                    <Input placeholder="mydailywork" />
                  </Form.Item>
                  <Form.Item name="allow_write" valuePropName="checked" label="Allow File Writes (build the app in an isolated workspace)">
                    <Switch />
                  </Form.Item>
                  <Form.Item name="verify_tests" valuePropName="checked" label="Verify Unit Tests (root tests/ via unittest — leave off for full-stack)">
                    <Switch />
                  </Form.Item>
                </Card>
              )}

              {agentType === 'forex' && (
                <Card size="small" title="Portfolio Manager Settings (MetaTrader 5)" style={{ marginBottom: 16, background: '#f8fafc' }}>
                  <Form.Item
                    name="long_horizon"
                    valuePropName="checked"
                    label="Multi-phase long-horizon mode"
                    tooltip="Uses the goal-driven prompt: finish when all phases are complete, not at a fixed step count. Per-pair tool calls when the goal requires them."
                  >
                    <Switch />
                  </Form.Item>
                  <Form.Item name="allow_orders" valuePropName="checked" label="Allow Live Orders (Disable Dry-Run)">
                    <Switch />
                  </Form.Item>
                  <Form.Item name="max_units" label="Max Units Per Order">
                    <InputNumber min={1} max={100000} style={{ width: '100%' }} />
                  </Form.Item>
                </Card>
              )}

              <Card size="small" title="Scoring & Delayed Recall" style={{ marginBottom: 16, background: '#f8fafc' }}>
                <Form.Item
                  name="success_checks_text"
                  label="Success checks (comma-separated)"
                  tooltip="Substrings that must appear in the final answer for task success."
                >
                  <Input placeholder={agentType === 'forex' ? 'e.g. EUR_USD, RSI, H4, open trade' : 'e.g. backend, /api/todos, docker compose'} />
                </Form.Item>
                {agentType === 'forex' && (
                  <Form.Item
                    name="early_checks_text"
                    label="Delayed-recall checks (comma-separated)"
                    tooltip="Facts from early phases (e.g. balance, currency) that must be restated in the final answer."
                  >
                    <Input placeholder="e.g. balance, currency" />
                  </Form.Item>
                )}
              </Card>

              <Card size="small" title="Experiment Recording (Results tab)" style={{ marginBottom: 16, background: '#f0f9ff' }}>
                <Paragraph type="secondary" style={{ fontSize: 12, marginBottom: 12 }}>
                  Every run is automatically saved on the Results tab as{' '}
                  <Text code>playground_&#123;agent&#125;_&#123;name&#125;__&#123;architecture&#125;</Text>
                  . Compare BA-HAM, Budgeted Retrieval, HiAgent, and APC under the same experiment name.
                </Paragraph>
                <Form.Item
                  name="experiment"
                  label="Experiment name"
                  tooltip="Short name only (e.g. experiment, mydailywork). The agent type and memory architecture are added automatically when saved."
                >
                  <Input placeholder="experiment" />
                </Form.Item>
              </Card>

              <Button type="primary" htmlType="submit" size="large" block loading={running && !batchLabel} disabled={running} icon={<ThunderboltOutlined />}>
                {running && !batchLabel ? 'Agent Executing...' : 'Initiate Agent Task'}
              </Button>
              {agentType === 'forex' && (
                <Button
                  size="large"
                  block
                  style={{ marginTop: 8 }}
                  loading={Boolean(batchLabel)}
                  disabled={running || forexTasks.length === 0}
                  onClick={runAllForexTasks}
                >
                  {batchLabel ? `Running ${batchLabel}` : `Run all T1–T18 (${forexTasks.length})`}
                </Button>
              )}
            </Form>
          </Card>
        </Col>

        <Col xs={24} lg={16}>
          {error && <Alert type="error" message="Execution Failed" description={error} showIcon className="mb" />}

          {running && (
            <Card style={{ textAlign: 'center', padding: '48px 0', background: '#f8fafc' }}>
              <Spin size="large" />
              <Title level={4} style={{ marginTop: 24 }}>{batchLabel ? `Running ${batchLabel}` : 'Agent is Active'}</Title>
              <Paragraph style={{ maxWidth: 480, margin: '0 auto' }} type="secondary">
                {batchLabel
                  ? `Running T1–T18 as one experiment. Current task: ${batchLabel}. Metrics are saved when the suite finishes.`
                  : <>The agent is autonomously reasoning, retrieving memories using the <strong>{form.getFieldValue('architecture')?.toUpperCase()}</strong> architecture, and executing tools in the workspace. This may take 10-30 seconds.</>}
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
              {result.extra?.experiment && (
                <Alert
                  type="success"
                  showIcon
                  className="mb"
                  message={`Saved: ${result.extra.agent_label || result.agent_type} · ${result.extra.experiment_name || result.extra.experiment_base} · ${result.extra.architecture_label || result.architecture?.toUpperCase()} (${result.extra.experiment_rows} run${result.extra.experiment_rows === 1 ? '' : 's'})`}
                  description={`Stored as ${result.extra.experiment}. Open the Results tab to compare architectures.`}
                />
              )}
              {result.extra && result.extra.recorded === false && result.extra.recording_error && (
                <Alert
                  type="warning"
                  showIcon
                  className="mb"
                  message="Run completed but was not saved as an experiment"
                  description={`The agent finished successfully, but recording failed: ${result.extra.recording_error}. The run is still available in the run history.`}
                />
              )}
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

                {result.long_horizon && (
                  <>
                    <Divider style={{ margin: '12px 0' }} orientation="left" plain>
                      <Text type="secondary" style={{ fontSize: 12 }}>Long-Horizon Memory Telemetry</Text>
                    </Divider>
                    <Row gutter={[16, 16]}>
                      <Col xs={12} sm={6}>
                        <Statistic
                          title="Horizon Utilization"
                          value={pct(result.long_horizon.horizon_utilization)}
                          suffix={<Text type="secondary" style={{ fontSize: 12 }}>of {result.long_horizon.max_steps}</Text>}
                        />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic title="Retrieval Calls" value={result.long_horizon.retrieval_calls} formatter={num} />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic title="Unique Mem. Items" value={result.long_horizon.unique_memory_items_retrieved} formatter={num} />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic title="Mem. Reuse Ratio" value={pct(result.long_horizon.memory_reuse_ratio)} />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic title="Tokens / Step" value={result.long_horizon.mean_tokens_per_step} formatter={num} />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic title="Cost-Norm. Success" value={Number(result.long_horizon.cost_normalized_success).toFixed(6)} />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic title="Tool Calls" value={result.long_horizon.tool_calls} />
                      </Col>
                      <Col xs={12} sm={6}>
                        <Statistic
                          title="Terminated By"
                          value={result.long_horizon.completed_via_finish ? 'FINISH' : 'HORIZON'}
                          valueStyle={{ color: result.long_horizon.completed_via_finish ? '#16a34a' : '#d97706' }}
                        />
                      </Col>
                    </Row>
                  </>
                )}

                <Divider style={{ margin: '12px 0' }} />

                <Title level={5}>Final Answer</Title>
                <div style={{ background: '#f1f5f9', padding: 16, borderRadius: 8, fontFamily: 'monospace', whiteSpace: 'pre-wrap', maxHeight: 300, overflowY: 'auto' }}>
                  {result.final_answer}
                </div>

                {result.agent_type === 'forex' && result.extra && (
                  <>
                    <Divider style={{ margin: '12px 0' }} />
                    <Title level={5}>{result.extra.suite ? 'T1–T18 suite metrics' : 'Forex Diagnostics'}</Title>
                    <Space size="large" wrap>
                      {result.extra.suite && (
                        <Statistic
                          title="Tasks passed"
                          value={`${result.extra.tasks_succeeded}/${result.extra.task_count}`}
                        />
                      )}
                      {result.extra.suite && result.extra.mean_success != null && (
                        <Statistic
                          title="Mean success"
                          value={(Number(result.extra.mean_success) * 100).toFixed(1)}
                          suffix="%"
                        />
                      )}
                      {!result.extra.suite && result.extra.task_id && (
                        <Statistic title="Task ID" value={result.extra.task_id} />
                      )}
                      {result.extra.checks_total > 0 && (
                        <Statistic title="Success Checks" value={`${result.extra.checks_passed}/${result.extra.checks_total}`} />
                      )}
                      {result.extra.delayed_recall_success != null && (
                        <Statistic
                          title={result.extra.suite ? 'Mean delayed recall' : 'Delayed Recall'}
                          value={(Number(result.extra.delayed_recall_success) * 100).toFixed(1)}
                          suffix="%"
                          valueStyle={{
                            color: Number(result.extra.delayed_recall_success) >= 1 ? '#16a34a' : '#d97706',
                          }}
                        />
                      )}
                      {result.extra.suite && result.extra.mean_score != null && (
                        <Statistic title="Mean score" value={Number(result.extra.mean_score).toFixed(2)} />
                      )}
                      {result.extra.long_horizon && (
                        <Statistic title="Mode" value={result.extra.suite ? 'T1–T18 SUITE' : 'MULTI-PHASE'} valueStyle={{ fontSize: 16 }} />
                      )}
                    </Space>
                    {result.extra.suite && result.extra.suite_tasks?.length > 0 && (
                      <Table
                        style={{ marginTop: 16 }}
                        size="small"
                        pagination={false}
                        rowKey="task_id"
                        dataSource={result.extra.suite_tasks}
                        columns={[
                          {
                            title: 'Task',
                            dataIndex: 'task_id',
                            render: (taskId, row) => forexTaskLabel({ task_id: taskId }) || row.tag,
                          },
                          {
                            title: 'Success',
                            dataIndex: 'success',
                            render: (ok) => <Tag color={ok ? 'success' : 'error'}>{ok ? 'PASS' : 'FAIL'}</Tag>,
                          },
                          {
                            title: 'Recall',
                            dataIndex: 'delayed_recall_success',
                            render: (value) => `${(Number(value) * 100).toFixed(0)}%`,
                          },
                          {
                            title: 'Checks',
                            render: (_, row) => `${row.checks_passed}/${row.checks_total}`,
                          },
                          { title: 'Steps', dataIndex: 'steps' },
                          { title: 'Tokens', dataIndex: 'token_cost', render: (value) => num(value) },
                          {
                            title: 'Tokens/step',
                            dataIndex: 'tokens_per_step',
                            render: (value) => num(value),
                          },
                        ]}
                      />
                    )}
                    {!result.extra.suite && result.extra.early_checks?.length > 0 && (
                      <Paragraph type="secondary" style={{ marginTop: 8, marginBottom: 0, fontSize: 12 }}>
                        Recall checks: {result.extra.early_checks.join(', ')}
                      </Paragraph>
                    )}
                  </>
                )}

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
                    {result.extra.workspace && (
                      <div style={{ marginTop: 12 }}>
                        <Text strong>Built application location:</Text>
                        <div style={{ background: '#f1f5f9', padding: 12, borderRadius: 8, marginTop: 4 }}>
                          <Text code>{result.extra.workspace}</Text>
                          <div style={{ marginTop: 8 }}>
                            <Text type="secondary">Template: </Text>
                            <Text code>{result.extra.build_template}</Text>
                          </div>
                          {result.extra.build_template === 'react_django' && (
                            <Paragraph style={{ marginTop: 8, marginBottom: 0, fontSize: 12 }}>
                              Run it with: <Text code>cd {result.extra.workspace} && docker compose up --build</Text>
                              {' '}(backend on :8000, frontend on :5173).
                            </Paragraph>
                          )}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </Card>

              {result.logs?.length > 0 && (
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
              )}
            </>
          )}
        </Col>
      </Row>
    </div>
  );
}

const EVIDENCE_SOURCES = [
  {
    value: 'forex',
    label: 'Portfolio Manager (MetaTrader 5)',
    blurb:
      'Independent Forex Portfolio Manager environment agent on MetaTrader 5. Architectures are interchangeable memory-controller backends; the task, tools, scoring, and portfolio-manager role stay fixed.',
  },
  {
    value: 'coding',
    label: 'App Build Agent',
    blurb:
      'Long-horizon agent that scaffolds and builds full applications in an isolated workspace, running tests and builds to verify the result.',
  },
];

// Labels match /api/experiment-group aggregates.
const DEMO_ARCHITECTURES = [
  { value: 'BA-HAM', label: 'BA-HAM (learned controller)' },
  { value: 'Budgeted Retrieval', label: 'Budgeted Retrieval (top-k under budget)' },
  { value: 'HiAgent', label: 'HiAgent (Subgoal-Centered Working)' },
  { value: 'Agentic Plan Caching', label: 'Agentic Plan Caching (APC)' },
];

const ARCHITECTURE_KEY_TO_LABEL = {
  baham: 'BA-HAM',
  'Budgeted Retrieval': 'Budgeted Retrieval',
  fixed_rag: 'Budgeted Retrieval',
  hiagent: 'HiAgent',
  agentic_plan_caching: 'Agentic Plan Caching',
};

const ARCH_LINE_COLORS = {
  'BA-HAM': '#0f766e',
  'Budgeted Retrieval': '#2563eb',
  HiAgent: '#b45309',
  'Agentic Plan Caching': '#334155',
};

function collectStepTraces(data) {
  const byArch = {};
  for (const row of data?.rows || []) {
    const actions = row.actions || row.tools;
    if (Array.isArray(actions) && actions.length) {
      byArch[row.architecture] = actions.map((action) => String(action || '').trim()).filter(Boolean);
    }
  }
  for (const row of data?.by_architecture || []) {
    if (byArch[row.architecture]) continue;
    const actions = row.actions || [];
    if (Array.isArray(actions) && actions.length) {
      byArch[row.architecture] = actions.map((action) => String(action || '').trim()).filter(Boolean);
    }
  }
  return DEMO_ARCHITECTURES.filter((arch) => byArch[arch.value]?.length).map((arch) => ({
    architecture: arch.value,
    actions: byArch[arch.value],
  }));
}

function ArchitectureStepTraces({ traces, filterArch }) {
  const visible = useMemo(() => {
    const list = traces || [];
    if (!filterArch || filterArch === 'all') return list;
    return list.filter((trace) => trace.architecture === filterArch);
  }, [traces, filterArch]);

  if (!visible.length) return null;

  return (
    <div className="stepTraceWrap">
      <div className="tokenChartHeader">
        <div>
          <Text strong>Actual steps</Text>
          <Paragraph type="secondary" className="tokenChartBlurb">
            Real tool sequence each architecture took on this experiment. This is
            the recorded run, not a shared-step projection.
          </Paragraph>
        </div>
      </div>
      {visible.map((trace) => (
        <div key={trace.architecture} className="stepTraceRow">
          <div className="stepTraceArch">
            <span
              className="tokenChartSwatch"
              style={{ background: ARCH_LINE_COLORS[trace.architecture] || '#64748b' }}
            />
            <Text strong>{trace.architecture}</Text>
            <Tag>{trace.actions.length} steps</Tag>
          </div>
          <ol className="stepTraceList">
            {trace.actions.map((action, idx) => (
              <li key={`${trace.architecture}-${idx}-${action}`}>
                <span className="stepTraceNum">{idx + 1}</span>
                <code className="stepTraceAction">{action}</code>
              </li>
            ))}
          </ol>
        </div>
      ))}
    </div>
  );
}

function chartHorizonSteps(curves) {
  const lengths = (curves || [])
    .map((c) => (c.points || []).length)
    .filter((n) => n > 0);
  if (!lengths.length) return 0;
  return Math.max(...lengths);
}

function chartSharedHorizon(curves) {
  const lengths = (curves || [])
    .map((c) => (c.points || []).length)
    .filter((n) => n > 0);
  if (!lengths.length) return 0;
  return Math.min(...lengths);
}

function buildTokenChartRows(curves) {
  const maxStep = chartHorizonSteps(curves);
  const rows = [];
  for (let step = 1; step <= maxStep; step += 1) {
    const row = { step };
    for (const curve of curves) {
      const point = (curve.points || []).find((p) => p.step === step);
      if (point) {
        row[curve.architecture] = point.cumulative;
        row[`${curve.architecture}__step`] = point.tokens;
      }
    }
    rows.push(row);
  }
  return rows;
}

function TokenStepTooltip({ active, payload, label, traces }) {
  if (!active || !payload?.length) return null;
  const present = payload.filter((entry) => entry.value != null);
  if (!present.length) return null;
  const actionsByArch = {};
  for (const trace of traces || []) {
    actionsByArch[trace.architecture] = trace.actions || [];
  }
  return (
    <div className="tokenChartTooltip">
      <div className="tokenChartTooltipTitle">Step {label}</div>
      {present.map((entry) => {
        const stepKey = `${entry.dataKey}__step`;
        const stepTokens = entry.payload?.[stepKey];
        const action = actionsByArch[entry.dataKey]?.[Number(label) - 1];
        return (
          <div key={entry.dataKey} className="tokenChartTooltipRow">
            <span className="tokenChartSwatch" style={{ background: entry.color }} />
            <span className="tokenChartName">
              {entry.dataKey}
              {action ? ` · ${action}` : ''}
            </span>
            <span className="tokenChartValue">
              {num(entry.value)} cum.
              {stepTokens != null ? ` · ${num(stepTokens)} this step` : ''}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function costsToCurve(architecture, seriesList) {
  const sharedLen = Math.min(...seriesList.map((s) => s.length).filter((n) => n > 0));
  const points = [];
  if (!Number.isFinite(sharedLen) || sharedLen <= 0) {
    return { architecture, runs: seriesList.length, points };
  }
  for (let idx = 0; idx < sharedLen; idx += 1) {
    const stepVals = seriesList.map((s) => s[idx]);
    const cumVals = seriesList.map((s) => s.slice(0, idx + 1).reduce((a, b) => a + b, 0));
    points.push({
      step: idx + 1,
      tokens: Math.round((stepVals.reduce((a, b) => a + b, 0) / stepVals.length) * 10) / 10,
      cumulative:
        Math.round((cumVals.reduce((a, b) => a + b, 0) / cumVals.length) * 10) / 10,
    });
  }
  return { architecture, runs: seriesList.length, points };
}

/** Build chart curves from experiment rows + persisted agent-run logs (API fallback). */
async function buildCurvesFromAgentRuns(experimentData) {
  const rows = experimentData?.rows || [];
  const agentType = experimentData?.agent_type;
  if (!rows.length || !agentType) return [];

  const summaries = await fetchJson(`/api/agent-runs?agent_type=${encodeURIComponent(agentType)}`);
  const byArch = {};
  const order = ['BA-HAM', 'Budgeted Retrieval', 'HiAgent', 'Agentic Plan Caching'];

  await Promise.all(
    rows.map(async (row) => {
      const label = row.architecture;
      const archKey = row.architecture_key || label;
      const tokenCost = Number(row.token_cost) || 0;
      const steps = Number(row.horizon_steps) || 0;
      const match = (summaries || []).find((s) => {
        const sArch = s.architecture;
        const sameArch =
          sArch === archKey ||
          ARCHITECTURE_KEY_TO_LABEL[sArch] === label ||
          sArch === label;
        if (!sameArch) return false;
        if (Number(s.token_cost) !== tokenCost) return false;
        if (steps && Number(s.steps) !== steps) return false;
        return true;
      });
      if (!match?.id) return;
      try {
        const detail = await fetchJson(`/api/agent-run/${encodeURIComponent(match.id)}`);
        const costs = (detail.logs || []).map((l) => Math.max(0, Number(l.token_cost) || 0));
        if (!costs.length) return;
        if (!byArch[label]) byArch[label] = [];
        byArch[label].push(costs);
      } catch {
        /* ignore missing run files */
      }
    })
  );

  return order
    .filter((label) => byArch[label]?.length)
    .map((label) => costsToCurve(label, byArch[label]));
}

function TokenStepChart({ curves, filterArch, loading, traces }) {
  const visible = useMemo(() => {
    const list = curves || [];
    if (!filterArch || filterArch === 'all') return list;
    return list.filter((c) => c.architecture === filterArch);
  }, [curves, filterArch]);

  const visibleTraces = useMemo(() => {
    const list = traces || [];
    if (!filterArch || filterArch === 'all') return list;
    return list.filter((trace) => trace.architecture === filterArch);
  }, [traces, filterArch]);

  const data = useMemo(() => buildTokenChartRows(visible), [visible]);
  const horizonSteps = useMemo(() => chartHorizonSteps(visible), [visible]);
  const sharedH = useMemo(() => chartSharedHorizon(visible), [visible]);

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: 32 }}>
        <Spin tip="Loading per-step token series…" />
      </div>
    );
  }

  if (!visible.length || !data.length) {
    return (
      <Empty
        image={Empty.PRESENTED_IMAGE_SIMPLE}
        description="No per-step token series for this experiment yet. New runs record step costs automatically."
      />
    );
  }

  return (
    <div className="tokenChartWrap">
      <div className="tokenChartHeader">
        <div>
          <Text strong>Token use by step</Text>
          <Paragraph type="secondary" className="tokenChartBlurb">
            {visible.length > 1
              ? `Cumulative tokens across each architecture's full recorded run (up to ${horizonSteps} steps). The dashed line is shared horizon H=${sharedH}: cumulative tokens there are Tokens @ H. A line that continues past H is extra-step spend.`
              : 'Cumulative tokens through the recorded agent loop. Lower, flatter curves mean a thriftier architecture on the same task.'}
          </Paragraph>
        </div>
        <Space size={[8, 4]} wrap>
          {visible.map((c) => (
            <Tag
              key={c.architecture}
              color={ARCH_LINE_COLORS[c.architecture] ? undefined : 'default'}
              style={{
                borderColor: ARCH_LINE_COLORS[c.architecture],
                color: ARCH_LINE_COLORS[c.architecture],
                background: 'transparent',
              }}
            >
              {c.architecture}
              {c.runs > 1 ? ` · mean of ${c.runs}` : ''}
            </Tag>
          ))}
        </Space>
      </div>
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={data} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="#e2e8f0" strokeDasharray="4 4" vertical={false} />
          <XAxis
            dataKey="step"
            tickLine={false}
            axisLine={{ stroke: '#cbd5e1' }}
            tick={{ fill: '#64748b', fontSize: 12 }}
            label={{ value: 'Step', position: 'insideBottom', offset: -2, fill: '#94a3b8', fontSize: 12 }}
          />
          <YAxis
            tickLine={false}
            axisLine={{ stroke: '#cbd5e1' }}
            tick={{ fill: '#64748b', fontSize: 12 }}
            width={56}
            tickFormatter={(v) => num(v)}
            label={{
              value: 'Cumulative tokens',
              angle: -90,
              position: 'insideLeft',
              offset: 10,
              fill: '#94a3b8',
              fontSize: 12,
            }}
          />
          <Tooltip content={<TokenStepTooltip traces={visibleTraces} />} />
          {visible.length > 1 && sharedH > 0 ? (
            <ReferenceLine
              x={sharedH}
              stroke="#94a3b8"
              strokeDasharray="6 4"
              label={{
                value: `H=${sharedH}`,
                fill: '#64748b',
                fontSize: 11,
                position: 'insideTopRight',
              }}
            />
          ) : null}
          <Legend
            verticalAlign="top"
            align="right"
            iconType="circle"
            wrapperStyle={{ paddingBottom: 8, fontSize: 12 }}
          />
          {visible.map((curve) => (
            <Line
              key={curve.architecture}
              type="monotone"
              dataKey={curve.architecture}
              name={curve.architecture}
              stroke={ARCH_LINE_COLORS[curve.architecture] || '#64748b'}
              strokeWidth={2.5}
              dot={{ r: 3.5, strokeWidth: 1.5, fill: '#fff' }}
              activeDot={{ r: 5 }}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function fmtCns(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  if (n === 0) return '0';
  if (n >= 0.01) return n.toFixed(4);
  return n.toExponential(3);
}

/** Maximize success / minimize cost: non-dominated points are Pareto-efficient. */
function markParetoEfficient(points) {
  return points.map((p) => {
    const dominated = points.some(
      (q) =>
        q.architecture !== p.architecture &&
        q.successPct >= p.successPct &&
        q.cost <= p.cost &&
        (q.successPct > p.successPct || q.cost < p.cost)
    );
    return { ...p, pareto: !dominated };
  });
}

function buildParetoPoints(byArchitecture) {
  const rows = (byArchitecture || []).filter(
    (r) => r && r.mean_cost != null && r.mean_success != null
  );
  const raw = rows.map((r) => {
    const success = Number(r.mean_success) || 0;
    const cost = Number(r.mean_cost) || 0;
    // Prefer API mean of per-run CNS (same as backend aggregates), not mean(s)/mean(c).
    const cns =
      r.mean_cost_normalized_success != null &&
      Number.isFinite(Number(r.mean_cost_normalized_success))
        ? Number(r.mean_cost_normalized_success)
        : success / Math.max(1, cost);
    const recallRaw = r.mean_delayed_recall_success;
    const recallMeasured = recallRaw != null && Number.isFinite(Number(recallRaw));
    return {
      architecture: r.architecture,
      label: r.label || r.architecture,
      cost,
      successPct: success * 100,
      recallPct: recallMeasured ? Number(recallRaw) * 100 : null,
      recallMeasured,
      robustnessPct: (Number(r.mean_robustness) || 0) * 100,
      cns,
      runs: r.runs || 0,
    };
  });
  const cnsVals = raw.map((p) => p.cns);
  const minCns = Math.min(...cnsVals);
  const maxCns = Math.max(...cnsVals);
  const span = maxCns - minCns;
  const sized = raw.map((p) => ({
    ...p,
    // Explicit radius so markers stay readable even when CNS values are tiny.
    radius: span > 0 ? 7 + (9 * (p.cns - minCns)) / span : 9,
  }));
  return markParetoEfficient(sized);
}

function ParetoScatterTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const p =
    payload.find((entry) => entry?.payload?.architecture && entry.name !== 'Pareto frontier')
      ?.payload || payload[0]?.payload;
  if (!p?.architecture) return null;
  return (
    <div className="tokenChartTooltip">
      <div className="tokenChartTooltipTitle">
        <span className="tokenChartSwatch" style={{ background: ARCH_LINE_COLORS[p.architecture] || '#64748b', marginRight: 8 }} />
        {p.label || p.architecture}
        {p.pareto ? ' · Pareto' : ''}
      </div>
      <div className="tokenChartTooltipRow">
        <span />
        <span className="tokenChartName">Task success</span>
        <span className="tokenChartValue">{p.successPct.toFixed(1)}%</span>
      </div>
      <div className="tokenChartTooltipRow">
        <span />
        <span className="tokenChartName">Token use (mean)</span>
        <span className="tokenChartValue">{num(p.cost)}</span>
      </div>
      <div className="tokenChartTooltipRow">
        <span />
        <span className="tokenChartName">CNS</span>
        <span className="tokenChartValue">{fmtCns(p.cns)}</span>
      </div>
      <div className="tokenChartTooltipRow">
        <span />
        <span className="tokenChartName">Delayed recall</span>
        <span className="tokenChartValue">
          {p.recallMeasured ? `${p.recallPct.toFixed(1)}%` : 'not measured'}
        </span>
      </div>
      <div className="tokenChartTooltipRow">
        <span />
        <span className="tokenChartName">Runs</span>
        <span className="tokenChartValue">{p.runs}</span>
      </div>
    </div>
  );
}

function ParetoDot(props) {
  const { cx, cy, payload, highlightArch } = props;
  if (cx == null || cy == null || !payload) return null;
  const color = ARCH_LINE_COLORS[payload.architecture] || '#64748b';
  const dimmed =
    highlightArch &&
    highlightArch !== 'all' &&
    payload.architecture !== highlightArch;
  const r = payload.radius || 9;
  const opacity = dimmed ? 0.3 : 1;
  return (
    <g opacity={opacity}>
      {payload.pareto && (
        <circle
          cx={cx}
          cy={cy}
          r={r + 6}
          fill="none"
          stroke={color}
          strokeWidth={1.75}
          strokeDasharray="3 2"
        />
      )}
      <circle cx={cx} cy={cy} r={r} fill={color} stroke="#fff" strokeWidth={2} />
      <text
        x={cx}
        y={cy - r - 10}
        textAnchor="middle"
        fill="#334155"
        fontSize={11}
        fontWeight={600}
      >
        {payload.architecture}
      </text>
    </g>
  );
}

/** Invisible shape so Scatter can still draw a connecting frontier line. */
function HiddenParetoAnchor() {
  return <g />;
}

function QualityCostParetoChart({ byArchitecture, filterArch }) {
  const points = useMemo(() => buildParetoPoints(byArchitecture), [byArchitecture]);
  const frontier = useMemo(
    () =>
      points
        .filter((p) => p.pareto)
        .slice()
        .sort((a, b) => a.cost - b.cost || b.successPct - a.successPct),
    [points]
  );

  if (!points.length) {
  return (
      <Empty
        image={Empty.PRESENTED_IMAGE_SIMPLE}
        description="No architecture aggregates yet for a quality–cost scatter."
      />
    );
  }

  const costs = points.map((p) => p.cost);
  const successes = points.map((p) => p.successPct);
  const minCost = Math.min(...costs);
  const maxCost = Math.max(...costs);
  const minSuccess = Math.min(...successes);
  const maxSuccess = Math.max(...successes);
  const xPad = Math.max(40, (maxCost - minCost) * 0.14 || maxCost * 0.1);
  const xDomain = [Math.max(0, minCost - xPad), maxCost + xPad];
  // Zoom Y around the data so tied-100% runs don't pin every marker to the top edge.
  const ySpan = Math.max(18, maxSuccess - minSuccess);
  const yPad = Math.max(6, ySpan * 0.35);
  let yMin = Math.max(0, minSuccess - yPad);
  let yMax = Math.min(105, maxSuccess + yPad);
  if (yMax - yMin < 18) {
    yMin = Math.max(0, maxSuccess - 16);
    yMax = Math.min(105, yMin + 20);
  }
  const highlight = filterArch && filterArch !== 'all' ? filterArch : 'all';

  return (
    <div className="tokenChartWrap paretoChartWrap">
      <div className="tokenChartHeader">
          <div>
          <Text strong>Quality–cost trade-off (Pareto / CNS)</Text>
          <Paragraph type="secondary" className="tokenChartBlurb">
            Task success vs mean token cost (upper-left is better). Dashed rings mark
            non-dominated Pareto points. Larger markers mean higher CNS (success /
            tokens); CNS is a ranking cue, not the Pareto rule.
          </Paragraph>
          </div>
        <Space size={[8, 4]} wrap>
          {points.map((p) => (
            <Tag
              key={p.architecture}
              style={{
                borderColor: ARCH_LINE_COLORS[p.architecture],
                color: ARCH_LINE_COLORS[p.architecture],
                background: 'transparent',
                opacity:
                  highlight !== 'all' && p.architecture !== highlight ? 0.4 : 1,
              }}
            >
              {p.architecture}
              {p.pareto ? ' · Pareto' : ''}
              {` · CNS ${fmtCns(p.cns)}`}
            </Tag>
          ))}
        </Space>
      </div>
      <ResponsiveContainer width="100%" height={360}>
        <ScatterChart margin={{ top: 36, right: 28, left: 8, bottom: 20 }}>
          <CartesianGrid stroke="#e2e8f0" strokeDasharray="4 4" />
          <XAxis
            type="number"
            dataKey="cost"
            name="Token use"
            domain={xDomain}
            tickLine={false}
            axisLine={{ stroke: '#cbd5e1' }}
            tick={{ fill: '#64748b', fontSize: 12 }}
            tickFormatter={(v) => num(v)}
            label={{
              value: 'Mean token cost → (lower better)',
              position: 'insideBottom',
              offset: -6,
              fill: '#94a3b8',
              fontSize: 12,
            }}
          />
          <YAxis
            type="number"
            dataKey="successPct"
            name="Success"
            domain={[yMin, yMax]}
            tickLine={false}
            axisLine={{ stroke: '#cbd5e1' }}
            tick={{ fill: '#64748b', fontSize: 12 }}
            width={52}
            tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
            label={{
              value: 'Task success',
              angle: -90,
              position: 'insideLeft',
              offset: 8,
              fill: '#94a3b8',
              fontSize: 12,
            }}
          />
          <Tooltip cursor={{ strokeDasharray: '4 4' }} content={<ParetoScatterTooltip />} />
          {frontier.length >= 2 && (
            <Scatter
              name="Pareto frontier"
              data={frontier}
              line={{ stroke: '#94a3b8', strokeWidth: 1.75, strokeDasharray: '6 4' }}
              lineJointType="linear"
              shape={<HiddenParetoAnchor />}
              legendType="none"
              isAnimationActive={false}
            />
          )}
          <Scatter
            name="Architectures"
            data={points}
            isAnimationActive={false}
            shape={(props) => <ParetoDot {...props} highlightArch={highlight} />}
          />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

// Results page: concise per-agent, per-architecture summary. Pick an agent and
// an architecture, then read headline metrics (success, delayed recall,
// robustness, token use, CNS) plus token-step and Pareto/CNS charts.
function AgentEvidence({ agentTypeHint, baseHint, archHint, refreshToken }) {
  const [source, setSource] = useState(agentTypeHint || 'coding');
  const [groups, setGroups] = useState([]);
  const [base, setBase] = useState(null);
  const [data, setData] = useState(null);
  const [arch, setArch] = useState('all');
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [forexEvalRunning, setForexEvalRunning] = useState(false);
  const [forexEvalResult, setForexEvalResult] = useState(null);
  const appliedBaseHint = React.useRef(null);
  const appliedArchHint = React.useRef(null);

  const meta = EVIDENCE_SOURCES.find((s) => s.value === source);
  const agentGroups = useMemo(
    () => groups.filter((g) => (g.agent_type || 'coding') === source),
    [groups, source]
  );

  const archLabel = useMemo(
    () => ARCHITECTURE_KEY_TO_LABEL[archHint] || archHint || null,
    [archHint]
  );

  const loadGroups = React.useCallback(() => {
    setLoading(true);
    fetchJson('/api/experiment-groups')
      .then((groups) => {
        setGroups(groups);
        setError(null);
      })
      .catch((e) => setError(e.message || 'Failed to fetch'))
      .finally(() => setLoading(false));
  }, []);

  const runForexEval = async () => {
    setForexEvalRunning(true);
    setForexEvalResult(null);
    try {
      const payload = await fetchJson('/api/forex-eval?limit=1', { method: 'POST' });
      setForexEvalResult(payload);
      setError(null);
    } catch (e) {
      setError(e.message || 'Forex evaluation failed');
    } finally {
      setForexEvalRunning(false);
    }
  };

  useEffect(() => {
    loadGroups();
  }, [loadGroups]);

  // Follow the agent that was just run, and refresh when a new run records.
  useEffect(() => {
    if (agentTypeHint) setSource(agentTypeHint);
  }, [agentTypeHint]);
  useEffect(() => {
    if (refreshToken) loadGroups();
  }, [refreshToken, loadGroups]);

  // When a run records, jump to the experiment it was saved into (once it is
  // present in the freshly loaded groups). Applied once per hint value so the
  // user can still switch experiments manually afterwards.
  useEffect(() => {
    if (
      baseHint &&
      baseHint !== appliedBaseHint.current &&
      agentGroups.some((g) => g.base === baseHint)
    ) {
      appliedBaseHint.current = baseHint;
      setBase(baseHint);
    }
  }, [baseHint, agentGroups]);

  // After a run, select the architecture that was just used.
  useEffect(() => {
    if (
      archLabel &&
      archLabel !== appliedArchHint.current &&
      DEMO_ARCHITECTURES.some((a) => a.value === archLabel)
    ) {
      appliedArchHint.current = archLabel;
      setArch(archLabel);
    }
  }, [archLabel]);

  // Keep a valid experiment selected for the current agent (without clobbering
  // a pending just-recorded hint).
  useEffect(() => {
    if (base && agentGroups.some((g) => g.base === base)) return;
    if (baseHint && agentGroups.some((g) => g.base === baseHint)) return;
    setBase(agentGroups[0]?.base || null);
  }, [agentGroups, base, baseHint]);

  const [tokenCurves, setTokenCurves] = useState([]);
  const [curvesLoading, setCurvesLoading] = useState(false);

  // Load the aggregated results; refetch after each new recording too.
  useEffect(() => {
    if (!base) {
      setData(null);
      setTokenCurves([]);
      return;
    }
    let cancelled = false;
    fetchJson(`/api/experiment-group/${base}`)
      .then((payload) => {
        if (cancelled) return;
        setData(payload);
        setError(null);
      })
      .catch((e) => {
        if (!cancelled) setError(e.message || 'Failed to fetch');
      });
    return () => {
      cancelled = true;
    };
  }, [base, refreshToken]);

  // Prefer API curves; if the dashboard image is older, rebuild from agent-run logs.
  useEffect(() => {
    if (!data) {
      setTokenCurves([]);
      return;
    }
    const fromApi = data.token_step_curves || [];
    if (fromApi.length) {
      setTokenCurves(fromApi);
      setCurvesLoading(false);
      return;
    }
    let cancelled = false;
    setCurvesLoading(true);
    buildCurvesFromAgentRuns(data)
      .then((curves) => {
        if (!cancelled) setTokenCurves(curves);
      })
      .catch(() => {
        if (!cancelled) setTokenCurves([]);
      })
      .finally(() => {
        if (!cancelled) setCurvesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [data]);

  const byArch = useMemo(() => data?.by_architecture || [], [data]);
  const byArchMap = useMemo(() => {
    const m = {};
    for (const row of byArch) m[row.architecture] = row;
    return m;
  }, [byArch]);
  const recordedCount = useMemo(() => byArch.length, [byArch]);

  const comparisonRows = useMemo(
    () =>
      DEMO_ARCHITECTURES.map(({ value, label }) => {
        const row = byArchMap[value];
        if (row) return { ...row, label, recorded: true };
        return {
          architecture: value,
          label,
          recorded: false,
          runs: 0,
          mean_success: null,
          mean_delayed_recall_success: null,
          mean_robustness: null,
          mean_cost: null,
          mean_cost_normalized_success: null,
          mean_horizon_steps: null,
          mean_tokens_per_step: null,
          mean_tokens_at_shared_horizon: null,
          mean_tail_tokens: null,
          mean_extra_steps: null,
          mean_shared_horizon_steps: null,
          actions: [],
        };
      }),
    [byArchMap]
  );

  const recordedArchRows = useMemo(
    () => comparisonRows.filter((r) => r.recorded),
    [comparisonRows]
  );

  const sharedH = useMemo(() => {
    const ints = [];
    for (const row of data?.rows || []) {
      for (const key of ['shared_horizon_steps', 'horizon_steps']) {
        const value = Number(row[key]);
        if (Number.isInteger(value) && value > 0) ints.push(value);
      }
    }
    if (ints.length) return Math.min(...ints);
    const fromSummary = Number(data?.summary?.shared_horizon_steps);
    if (Number.isInteger(fromSummary) && fromSummary > 0) return fromSummary;
    return null;
  }, [data]);

  // Delayed recall is only meaningful when it was actually measured (coding runs
  // with success checks). Track which architectures have measured rows.
  const measuredByArch = useMemo(() => {
    const m = {};
    for (const r of data?.rows || []) {
      if (Number(r.delayed_recall_measured) === 1) m[r.architecture] = true;
    }
    return m;
  }, [data]);
  const anyMeasured = useMemo(
    () => (data?.rows || []).some((r) => Number(r.delayed_recall_measured) === 1),
    [data]
  );

  const selected = useMemo(
    () => (arch === 'all' ? null : byArchMap[arch] || null),
    [byArchMap, arch]
  );
  const selectedLabel = useMemo(
    () => DEMO_ARCHITECTURES.find((a) => a.value === arch)?.label || arch,
    [arch]
  );

  const fmtPct = (v) => `${((Number(v) || 0) * 100).toFixed(1)}%`;
  const fmtCell = (v, recorded) => (recorded && v != null ? fmtPct(v) : '—');
  const recallCell = (row) =>
    row.recorded && measuredByArch[row.architecture]
      ? fmtPct(row.mean_delayed_recall_success)
      : '—';

  const stepTraces = useMemo(() => collectStepTraces(data), [data]);
  const stepsByArch = useMemo(() => {
    const m = {};
    for (const trace of stepTraces) m[trace.architecture] = trace.actions.length;
    return m;
  }, [stepTraces]);

  const columns = [
    { title: 'Architecture', dataIndex: 'architecture', key: 'architecture' },
    {
      title: 'Runs',
      dataIndex: 'runs',
      key: 'runs',
      width: 70,
      render: (v, r) => (r.recorded ? v : '—'),
    },
    {
      title: 'Steps',
      key: 'steps',
      width: 80,
      sorter: (a, b) =>
        (stepsByArch[a.architecture] || a.mean_horizon_steps || 0) -
        (stepsByArch[b.architecture] || b.mean_horizon_steps || 0),
      render: (_, r) => {
        if (!r.recorded) return '—';
        const counted = stepsByArch[r.architecture];
        if (counted) return counted;
        const mean = Number(r.mean_horizon_steps);
        if (!Number.isFinite(mean) || mean <= 0) return '—';
        return Number.isInteger(mean) ? mean : mean.toFixed(1);
      },
    },
    {
      title: 'Task success',
      key: 'success',
      width: 130,
      sorter: (a, b) => (a.mean_success || 0) - (b.mean_success || 0),
      render: (_, r) => fmtCell(r.mean_success, r.recorded),
    },
    {
      title: 'Delayed recall',
      key: 'recall',
      width: 140,
      render: (_, r) => recallCell(r),
    },
    {
      title: 'Robustness',
      key: 'robustness',
      width: 120,
      sorter: (a, b) => (a.mean_robustness || 0) - (b.mean_robustness || 0),
      render: (_, r) => fmtCell(r.mean_robustness, r.recorded),
    },
    {
      title: 'Token use (mean)',
      key: 'cost',
      width: 150,
      sorter: (a, b) => (a.mean_cost || 0) - (b.mean_cost || 0),
      render: (_, r) => (r.recorded && r.mean_cost != null ? num(r.mean_cost) : '—'),
    },
    {
      title: 'Tokens / step',
      key: 'tokensPerStep',
      width: 130,
      sorter: (a, b) => (a.mean_tokens_per_step || 0) - (b.mean_tokens_per_step || 0),
      render: (_, r) =>
        r.recorded && r.mean_tokens_per_step != null ? num(r.mean_tokens_per_step) : '—',
    },
    {
      title: (
        <span
          title="Prefix tokens through the shortest completed run in this comparison (shared horizon H). Needs per-step traces."
        >
          {sharedH ? `Tokens @ H=${sharedH}` : 'Tokens @ H'}
        </span>
      ),
      key: 'tokensAtH',
      width: 130,
      sorter: (a, b) =>
        (a.mean_tokens_at_shared_horizon || 0) - (b.mean_tokens_at_shared_horizon || 0),
      render: (_, r) =>
        r.recorded && r.mean_tokens_at_shared_horizon != null
          ? num(r.mean_tokens_at_shared_horizon)
          : '—',
    },
    {
      title: 'Extra-step tokens',
      key: 'tailTokens',
      width: 150,
      sorter: (a, b) => (a.mean_tail_tokens || 0) - (b.mean_tail_tokens || 0),
      render: (_, r) =>
        r.recorded && r.mean_tail_tokens != null ? num(r.mean_tail_tokens) : '—',
    },
    {
      title: 'CNS',
      key: 'cns',
      width: 110,
      sorter: (a, b) =>
        (a.mean_cost_normalized_success || 0) - (b.mean_cost_normalized_success || 0),
      render: (_, r) =>
        r.recorded && r.mean_cost_normalized_success != null
          ? fmtCns(r.mean_cost_normalized_success)
          : '—',
    },
  ];

  return (
    <>
      {error && (
                        <Alert
          type="error"
          message="Results error"
          description={
            <Space direction="vertical" size={8}>
              <span>{error}</span>
              <Button size="small" onClick={loadGroups}>
                Retry
              </Button>
            </Space>
          }
                          showIcon
          closable
                          className="mb"
          onClose={() => setError(null)}
        />
      )}
      <Card className="mb">
        <Space wrap align="center" size={[12, 8]}>
          <Text type="secondary" strong>Agent:</Text>
                                <Select
            size="small"
            style={{ width: 220 }}
            value={source}
            onChange={setSource}
            options={EVIDENCE_SOURCES.map((s) => ({ value: s.value, label: s.label }))}
          />
          <Text type="secondary" strong>Experiment:</Text>
          <Select
            size="small"
            style={{ minWidth: 320 }}
            value={base}
            onChange={setBase}
            placeholder="No experiments yet"
            options={agentGroups.map((g) => ({
              value: g.base,
              label: `${g.agent_label || g.agent_type} · ${g.name || g.base} (${g.runs} arch · ${g.rows} rows)`,
            }))}
          />
          <Text type="secondary" strong>Architecture type:</Text>
                                <Select
            size="small"
            style={{ minWidth: 300 }}
            value={arch}
            onChange={setArch}
            disabled={!base}
                                  options={[
              {
                value: 'all',
                label: `All architectures — comparison (${recordedCount}/${DEMO_ARCHITECTURES.length})`,
              },
              ...DEMO_ARCHITECTURES.map((a) => ({
                value: a.value,
                label: byArchMap[a.value] ? a.label : `${a.label} (no runs yet)`,
              })),
            ]}
          />
          <Button size="small" icon={<HistoryOutlined />} onClick={loadGroups}>
            Refresh
                                </Button>
                              </Space>
        <Paragraph type="secondary" style={{ marginTop: 10, marginBottom: 0, fontSize: 13 }}>
          {meta?.blurb}
                              </Paragraph>
        {source === 'forex' && (
          <div style={{ marginTop: 12 }}>
                              <Space wrap>
              <Button
                size="small"
                type="primary"
                loading={forexEvalRunning}
                icon={<ExperimentOutlined />}
                onClick={runForexEval}
              >
                Run multi-arch portfolio-manager eval (1 task)
                                </Button>
              <Text type="secondary" style={{ fontSize: 12 }}>
                Batch-runs the same Portfolio Manager task across BA-HAM, Budgeted Retrieval, HiAgent, and APC memory backends.
              </Text>
                              </Space>
            {forexEvalResult && (
                                <Alert
                                  type="success"
                                  showIcon
                style={{ marginTop: 10 }}
                message={`Portfolio Manager eval saved: ${forexEvalResult.run}`}
                description={
                  <pre style={{ margin: 0, fontSize: 11, whiteSpace: 'pre-wrap' }}>
                    {JSON.stringify(forexEvalResult.summary, null, 2)}
                  </pre>
                }
              />
            )}
          </div>
                              )}
                            </Card>

      {!base && !loading ? (
        <Card>
          <Empty
            description={
              <span>
                No <Text strong>{meta?.label}</Text> experiments recorded yet. Open the{' '}
                <Text strong>Experiment</Text> tab and run the {meta?.label} — every run is
                saved and summarized here.
              </span>
            }
          />
                            </Card>
      ) : arch === 'all' ? (
        <>
          <Card
            className="mb"
            title={
              <Space>
                <Text strong>Architecture comparison</Text>
                {data?.summary?.task_count ? (
                  <Tag color="blue">{data.summary.task_count} task{data.summary.task_count === 1 ? '' : 's'}</Tag>
                ) : null}
              </Space>
            }
          >
            <Table
              rowKey="architecture"
              dataSource={comparisonRows}
              columns={columns}
              size="small"
              pagination={false}
              onRow={(r) => ({
                onClick: () => setArch(r.architecture),
                style: { cursor: 'pointer' },
              })}
            />
            <Paragraph type="secondary" style={{ marginTop: 10, marginBottom: 0, fontSize: 12 }}>
              Tokens/step separates cheaper prompts from a shorter loop. Tokens @ H
              {sharedH ? `=${sharedH}` : ''} is the prefix through the shortest completed
              run in the matched comparison; extra-step tokens are the tail after that
              horizon. Both need per-step traces.
            </Paragraph>
            {!anyMeasured && (
              <Paragraph type="secondary" style={{ marginTop: 10, marginBottom: 0, fontSize: 12 }}>
                Delayed recall shows “—” when no early-step facts could be inferred. Add recall
                checks manually, or run a task that produces tool output before the final answer.
                              </Paragraph>
            )}
                            </Card>
          {stepTraces.length > 0 && (
            <Card className="mb">
              <ArchitectureStepTraces traces={stepTraces} filterArch="all" />
            </Card>
          )}
          <Card className="mb">
            <TokenStepChart
              curves={tokenCurves}
              filterArch="all"
              loading={curvesLoading}
              traces={stepTraces}
            />
          </Card>
          <Card>
            <QualityCostParetoChart byArchitecture={recordedArchRows} filterArch="all" />
          </Card>
        </>
      ) : selected ? (
        <>
          <Card
            className="mb"
            title={
              <Space>
                <Text strong>{selectedLabel}</Text>
                <Tag>{selected.runs} run{selected.runs === 1 ? '' : 's'}</Tag>
              </Space>
            }
          >
            <Row gutter={[16, 16]}>
              <Col xs={12} md={6} lg={4}>
                <Statistic
                  title="Task success"
                  value={(Number(selected.mean_success) || 0) * 100}
                  precision={1}
                  suffix="%"
                  valueStyle={{ color: '#16a34a' }}
                />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic
                  title="Delayed recall"
                  value={
                    measuredByArch[selected.architecture]
                      ? (Number(selected.mean_delayed_recall_success) || 0) * 100
                      : null
                  }
                  precision={1}
                  suffix={measuredByArch[selected.architecture] ? '%' : ''}
                  formatter={
                    measuredByArch[selected.architecture]
                      ? undefined
                      : () => 'not measured'
                  }
                />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic
                  title="Robustness"
                  value={(Number(selected.mean_robustness) || 0) * 100}
                  precision={1}
                  suffix="%"
                />
              </Col>
              <Col xs={12} md={6} lg={4}>
                <Statistic
                  title="Steps"
                  value={
                    stepsByArch[selected.architecture] ||
                    selected.mean_horizon_steps ||
                    0
                  }
                />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic title="Token use (mean)" value={selected.mean_cost} formatter={num} />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic
                  title="Tokens / step"
                  value={selected.mean_tokens_per_step}
                  formatter={num}
                />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic
                  title={sharedH ? `Tokens @ H=${sharedH}` : 'Tokens @ H'}
                  value={selected.mean_tokens_at_shared_horizon}
                  formatter={selected.mean_tokens_at_shared_horizon == null ? () => '—' : num}
                />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic
                  title="Extra-step tokens"
                  value={selected.mean_tail_tokens}
                  formatter={selected.mean_tail_tokens == null ? () => '—' : num}
                />
              </Col>
              <Col xs={12} md={6} lg={5}>
                <Statistic
                  title="CNS"
                  value={fmtCns(selected.mean_cost_normalized_success)}
                />
                          </Col>
                        </Row>
          </Card>
          {stepTraces.some((trace) => trace.architecture === selected.architecture) && (
            <Card className="mb">
              <ArchitectureStepTraces traces={stepTraces} filterArch={selected.architecture} />
            </Card>
          )}
          <Card className="mb">
            <TokenStepChart
              curves={tokenCurves}
              filterArch={selected.architecture}
              loading={curvesLoading}
              traces={stepTraces}
                          />
                        </Card>
          <Card>
            <QualityCostParetoChart
              byArchitecture={recordedArchRows}
              filterArch={selected.architecture}
                          />
                        </Card>
                      </>
      ) : (
        <Card title={selectedLabel}>
          <Empty
            description={
              <span>
                No <Text strong>{selectedLabel}</Text> runs recorded in this experiment yet.
                Open the <Text strong>Experiment</Text> tab, pick this architecture, and run
                the same goal to add it to the comparison.
              </span>
            }
          />
        </Card>
                    )}
                  </>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState('playground');
  const [resultsAgent, setResultsAgent] = useState('coding');
  const [resultsBase, setResultsBase] = useState(null);
  const [resultsArch, setResultsArch] = useState(null);
  const [refreshToken, setRefreshToken] = useState(0);

  // After an Experiment-tab run is recorded, jump to the Results tab, select
  // the agent, experiment, and architecture that were just run, and refresh.
  const handleRecorded = (agentType, base, architecture) => {
    if (agentType) setResultsAgent(agentType);
    if (base) setResultsBase(base);
    if (architecture) setResultsArch(architecture);
    setRefreshToken((n) => n + 1);
    setActiveTab('dashboard');
  };

  return (
    <ConfigProvider theme={{ algorithm: theme.defaultAlgorithm, token: { colorPrimary: '#1d4ed8', borderRadius: 12 } }}>
      <Layout className="page">
        <Header className="header">
          <div>
            <Title level={3} className="headerTitle"><DashboardOutlined /> Budget-Aware Hierarchical Agent Memory (BA-HAM)</Title>
            <Text className="headerText">Does budget-aware hierarchical memory improve the quality–cost trade-off of long-horizon agents versus Budgeted Retrieval, HiAgent, and Agentic Plan Caching?</Text>
          </div>
        </Header>
        <Content className="content">
          <Tabs
            activeKey={activeTab}
            onChange={setActiveTab}
            items={[
              {
                key: 'playground',
                label: (
                  <span>
                    <PlayCircleOutlined />
                    Experiment
                  </span>
                ),
                children: <AgentPlayground onRecorded={handleRecorded} />,
              },
              {
                key: 'dashboard',
                label: (
                  <span>
                    <DashboardOutlined />
                    Results
                  </span>
                ),
                children: (
                  <AgentEvidence
                    agentTypeHint={resultsAgent}
                    baseHint={resultsBase}
                    archHint={resultsArch}
                    refreshToken={refreshToken}
                  />
                ),
              }
            ]}
          />
        </Content>
      </Layout>
    </ConfigProvider>
  );
}

createRoot(document.getElementById('root')).render(<App />);
