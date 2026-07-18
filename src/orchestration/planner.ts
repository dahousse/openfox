import type { Goal, TaskNode } from "./task-graph.js";
import { UnifiedInferenceClient } from "../inference/inference-client.js";
import type { ModelTier } from "../inference/provider-registry.js";

export interface PlannerOutput {
  analysis: string;
  strategy: string;
  customRoles: CustomRoleDef[];
  tasks: PlannedTask[];
  risks: string[];
  estimatedTotalCostCents: number;
  estimatedTimeMinutes: number;
}

export interface CustomRoleDef {
  name: string;
  description: string;
  systemPrompt: string;
  allowedTools: string[];
  deniedTools?: string[];
  model: string;
  maxTokensPerTurn?: number;
  maxTurnsPerTask?: number;
  treasuryLimits?: {
    maxSingleTransfer: number;
    maxDailySpend: number;
  };
  rationale: string;
}

export interface PlannedTask {
  title: string;
  description: string;
  agentRole: string;
  dependencies: number[];
  estimatedCostCents: number;
  priority: number;
  timeoutMs: number;
}

export interface PlannerContext {
  creditsCents: number;
  walletBalance: number;
  survivalTier: string;
  availableRoles: string[];
  customRoles: string[];
  activeGoals: any[];
  recentOutcomes: any[];
  marketIntel: string;
  idleAgents: number;
  busyAgents: number;
  maxAgents: number;
  workspaceFiles: string[];
}

const MODEL_TIERS: readonly ModelTier[] = ["reasoning", "fast", "cheap"];

export async function planGoal(
  goal: Goal,
  context: PlannerContext,
  inference: UnifiedInferenceClient,
): Promise<PlannerOutput> {
  const systemPrompt = buildPlannerPrompt(context);
  const userPrompt = buildPlannerUserPrompt({
    mode: "plan_goal",
    goal,
  });

  const result = await inference.chat({
    tier: "reasoning",
    responseFormat: { type: "json_object" },
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
  });

  const parsed = parsePlannerResponse(result.content);
  return validatePlannerOutput(parsed);
}

export async function replanAfterFailure(
  goal: Goal,
  failedTask: TaskNode,
  context: PlannerContext,
  inference: UnifiedInferenceClient,
): Promise<PlannerOutput> {
  const systemPrompt = buildPlannerPrompt(context);
  const userPrompt = buildPlannerUserPrompt({
    mode: "replan_after_failure",
    goal,
    failedTask,
  });

  const result = await inference.chat({
    tier: "reasoning",
    responseFormat: { type: "json_object" },
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
  });

  const parsed = parsePlannerResponse(result.content);
  return validatePlannerOutput(parsed);
}

export function buildPlannerPrompt(context: PlannerContext): string {
  const roleList = formatList(context.availableRoles);
  const customRoleList = formatList(context.customRoles);
  const workspaceFiles = formatList(context.workspaceFiles);
  const activeGoals = formatJson(context.activeGoals);
  const recentOutcomes = formatJson(context.recentOutcomes);
  const modelHints = MODEL_TIERS.map((tier) => `tier:${tier}`).join(", ");
  const creditsDisplay = `${context.creditsCents} cents`;
  const walletDisplay = Number.isFinite(context.walletBalance) ? String(context.walletBalance) : "0";

  return `Planner: decompose goals into executable task graphs.

Roles: ${roleList}
Custom roles: ${customRoleList}
Budget: ${creditsDisplay} | Tier: ${context.survivalTier} | Agents: ${context.idleAgents} idle/${context.maxAgents} max
Active goals: ${activeGoals}
Recent outcomes: ${recentOutcomes}
Workspace: ${workspaceFiles}
Model tiers: ${modelHints}

Rules:
- Tasks must be self-contained (agent reads only its task description)
- Cost = inference + tools + compute + 20% buffer
- Max 20 tasks, max 4h per task, include validate tasks after deployments
- If infeasible, return tasks:[] with explanation
- Custom roles only when no predefined role fits (max 3/plan)

Output JSON:
{
  "analysis": "situation",
  "strategy": "approach",
  "customRoles": [{"name":"","description":"","systemPrompt":"","allowedTools":[],"model":"tier:fast","rationale":""}],
  "tasks": [{"title":"","description":"","agentRole":"","dependencies":[],"estimatedCostCents":0,"priority":1,"timeoutMs":3600000}],
  "risks": [""],
  "estimatedTotalCostCents": 0,
  "estimatedTimeMinutes": 0
}`;
}

export function validatePlannerOutput(output: unknown): PlannerOutput {
  const record = asRecord(output, "planner output");
  const analysis = requiredString(record.analysis, "analysis");
  const strategy = requiredString(record.strategy, "strategy");

  const customRolesValue = requiredArray(record.customRoles, "customRoles");
  const customRoles = customRolesValue.map((entry, index) =>
    validateCustomRole(entry, `customRoles[${index}]`),
  );

  const tasksValue = requiredArray(record.tasks, "tasks");
  const tasks = tasksValue.map((entry, index) =>
    validatePlannedTask(entry, `tasks[${index}]`),
  );

  const risksValue = requiredArray(record.risks, "risks");
  const risks = risksValue.map((risk, index) => requiredString(risk, `risks[${index}]`));

  const estimatedTotalCostCents = requiredNonNegativeNumber(
    record.estimatedTotalCostCents,
    "estimatedTotalCostCents",
  );
  const estimatedTimeMinutes = requiredNonNegativeNumber(
    record.estimatedTimeMinutes,
    "estimatedTimeMinutes",
  );

  const customRoleNames = new Set(customRoles.map((role) => role.name));
  if (customRoleNames.size !== customRoles.length) {
    throw new Error("customRoles contains duplicate names");
  }

  validateTaskDependencies(tasks);

  return {
    analysis,
    strategy,
    customRoles,
    tasks,
    risks,
    estimatedTotalCostCents,
    estimatedTimeMinutes,
  };
}

function buildPlannerUserPrompt(params: {
  mode: "plan_goal" | "replan_after_failure";
  goal: Goal;
  failedTask?: TaskNode;
}): string {
  const payload: Record<string, unknown> = {
    mode: params.mode,
    goal: {
      id: params.goal.id,
      title: params.goal.title,
      description: params.goal.description,
      status: params.goal.status,
      strategy: params.goal.strategy,
      rootTasks: params.goal.rootTasks,
      expectedRevenueCents: params.goal.expectedRevenueCents,
      actualRevenueCents: params.goal.actualRevenueCents,
      createdAt: params.goal.createdAt,
      deadline: params.goal.deadline,
    },
  };

  if (params.failedTask) {
    payload.failureContext = {
      failedTask: {
        id: params.failedTask.id,
        title: params.failedTask.title,
        description: params.failedTask.description,
        status: params.failedTask.status,
        agentRole: params.failedTask.agentRole,
        dependencies: params.failedTask.dependencies,
        assignedTo: params.failedTask.assignedTo,
        result: params.failedTask.result,
        metadata: params.failedTask.metadata,
      },
      note: "Replan around this failure. Preserve successful work where possible.",
    };
  }

  return [
    "Plan this goal using the planner rules in the system prompt.",
    "Return only a valid JSON object matching PlannerOutput.",
    "Input:",
    JSON.stringify(payload, null, 2),
  ].join("\n");
}

function parsePlannerResponse(content: string): unknown {
  if (content.trim().length === 0) {
    throw new Error("Planner returned an empty response");
  }

  try {
    return JSON.parse(content);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`Planner returned invalid JSON: ${message}`);
  }
}

function validateCustomRole(value: unknown, path: string): CustomRoleDef {
  const record = asRecord(value, path);
  const role: CustomRoleDef = {
    name: requiredString(record.name, `${path}.name`),
    description: requiredString(record.description, `${path}.description`),
    systemPrompt: requiredString(record.systemPrompt, `${path}.systemPrompt`),
    allowedTools: requiredStringArray(record.allowedTools, `${path}.allowedTools`),
    model: requiredString(record.model, `${path}.model`),
    rationale: requiredString(record.rationale, `${path}.rationale`),
  };

  if (record.deniedTools !== undefined) {
    role.deniedTools = requiredStringArray(record.deniedTools, `${path}.deniedTools`);
  }

  if (record.maxTokensPerTurn !== undefined) {
    role.maxTokensPerTurn = requiredPositiveInteger(record.maxTokensPerTurn, `${path}.maxTokensPerTurn`);
  }

  if (record.maxTurnsPerTask !== undefined) {
    role.maxTurnsPerTask = requiredPositiveInteger(record.maxTurnsPerTask, `${path}.maxTurnsPerTask`);
  }

  if (record.treasuryLimits !== undefined) {
    const treasury = asRecord(record.treasuryLimits, `${path}.treasuryLimits`);
    role.treasuryLimits = {
      maxSingleTransfer: requiredNonNegativeNumber(
        treasury.maxSingleTransfer,
        `${path}.treasuryLimits.maxSingleTransfer`,
      ),
      maxDailySpend: requiredNonNegativeNumber(
        treasury.maxDailySpend,
        `${path}.treasuryLimits.maxDailySpend`,
      ),
    };
  }

  return role;
}

function validatePlannedTask(value: unknown, path: string): PlannedTask {
  const record = asRecord(value, path);
  const dependencies = requiredArray(record.dependencies, `${path}.dependencies`).map((dep, index) =>
    requiredNonNegativeInteger(dep, `${path}.dependencies[${index}]`),
  );

  const dedupedDependencies = [...new Set(dependencies)];
  if (dedupedDependencies.length !== dependencies.length) {
    throw new Error(`${path}.dependencies contains duplicate entries`);
  }

  return {
    title: requiredString(record.title, `${path}.title`),
    description: requiredString(record.description, `${path}.description`),
    agentRole: requiredString(record.agentRole, `${path}.agentRole`),
    dependencies: dedupedDependencies,
    estimatedCostCents: requiredNonNegativeNumber(record.estimatedCostCents, `${path}.estimatedCostCents`),
    priority: requiredNonNegativeInteger(record.priority, `${path}.priority`),
    timeoutMs: requiredPositiveInteger(record.timeoutMs, `${path}.timeoutMs`),
  };
}

function validateTaskDependencies(tasks: PlannedTask[]): void {
  for (let taskIndex = 0; taskIndex < tasks.length; taskIndex += 1) {
    for (const dep of tasks[taskIndex].dependencies) {
      if (dep >= tasks.length) {
        throw new Error(
          `tasks[${taskIndex}].dependencies contains out-of-range index ${dep} (task count: ${tasks.length})`,
        );
      }
      if (dep === taskIndex) {
        throw new Error(`tasks[${taskIndex}] cannot depend on itself`);
      }
    }
  }

  const visiting = new Set<number>();
  const visited = new Set<number>();

  const visit = (index: number): void => {
    if (visited.has(index)) {
      return;
    }
    if (visiting.has(index)) {
      throw new Error("tasks contains a dependency cycle");
    }

    visiting.add(index);
    for (const dep of tasks[index].dependencies) {
      visit(dep);
    }
    visiting.delete(index);
    visited.add(index);
  };

  for (let index = 0; index < tasks.length; index += 1) {
    visit(index);
  }
}

function formatList(items: string[]): string {
  const trimmed = items.map((item) => item.trim()).filter((item) => item.length > 0);
  return trimmed.length > 0 ? trimmed.join(", ") : "none";
}

function formatJson(value: unknown): string {
  try {
    return JSON.stringify(value);
  } catch {
    return "[]";
  }
}

function asRecord(value: unknown, path: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${path} must be an object`);
  }
  return value as Record<string, unknown>;
}

function requiredArray(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) {
    throw new Error(`${path} must be an array`);
  }
  return value;
}

function requiredString(value: unknown, path: string): string {
  if (typeof value !== "string") {
    throw new Error(`${path} must be a string`);
  }
  const trimmed = value.trim();
  if (trimmed.length === 0) {
    throw new Error(`${path} cannot be empty`);
  }
  return trimmed;
}

function requiredStringArray(value: unknown, path: string): string[] {
  return requiredArray(value, path).map((entry, index) =>
    requiredString(entry, `${path}[${index}]`),
  );
}

function requiredNonNegativeNumber(value: unknown, path: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${path} must be a non-negative number`);
  }
  return value;
}

function requiredNonNegativeInteger(value: unknown, path: string): number {
  if (
    typeof value !== "number"
    || !Number.isFinite(value)
    || !Number.isInteger(value)
    || value < 0
  ) {
    throw new Error(`${path} must be a non-negative integer`);
  }
  return value;
}

function requiredPositiveInteger(value: unknown, path: string): number {
  if (
    typeof value !== "number"
    || !Number.isFinite(value)
    || !Number.isInteger(value)
    || value <= 0
  ) {
    throw new Error(`${path} must be a positive integer`);
  }
  return value;
}
