const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000/api/v1";

export type ComponentStatus = {
  name: string;
  status: "available" | "unavailable" | "not_implemented";
  detail?: string | null;
};

export type HealthResponse = {
  status: "ok" | "degraded";
  app: string;
  version: string;
  environment: string;
  database: ComponentStatus;
  components: ComponentStatus[];
};

export type SystemInfo = {
  app: string;
  version: string;
  environment: string;
  python_version: string;
  api_prefix: string;
  paths: Record<string, string>;
  features: Record<string, boolean>;
};

export type ModelRegistryEntry = {
  model_name: string;
  architecture: string;
  version: string;
  training_dataset?: string;
  checkpoint_location?: string;
};

export type ModelRegistry = {
  models: ModelRegistryEntry[];
  active_model_id: string | null;
  note?: string;
};

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: { Accept: "application/json", ...(init?.headers ?? {}) },
      ...init,
    });
  } catch {
    throw new ApiError(
      "Cannot reach the analysis backend. Start it on port 8000 and try again.",
    );
  }
  if (!response.ok) {
    throw new ApiError(`Request failed with status ${response.status}`, response.status);
  }
  return (await response.json()) as T;
}

export const api = {
  baseUrl: API_BASE_URL,
  health: () => request<HealthResponse>("/health"),
  systemInfo: () => request<SystemInfo>("/system/info"),
  models: () => request<ModelRegistry>("/models"),
};
