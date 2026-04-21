import type { components } from "./schema";

export type JobDetail = components["schemas"]["JobDetail"];
export type JobStatus = components["schemas"]["JobStatus"];
export type CreateJobResponse = components["schemas"]["CreateJobResponse"];

// Error envelope isn't in the OpenAPI schema (defined only in the exception
// handler), so we mirror it by hand.
export interface ErrorResponse {
  error: { code: string; message: string };
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let code = "http_error";
    let message = res.statusText;
    try {
      const body = (await res.json()) as ErrorResponse;
      code = body.error.code;
      message = body.error.message;
    } catch {
      // not json — leave defaults
    }
    throw new ApiError(res.status, code, message);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  listJobs: () => request<JobDetail[]>("/api/jobs"),
  getJob: (id: string) => request<JobDetail>(`/api/jobs/${id}`),
  createJob: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<CreateJobResponse>("/api/jobs", {
      method: "POST",
      body: form,
    });
  },
  deleteJob: (id: string) =>
    request<void>(`/api/jobs/${id}`, { method: "DELETE" }),
  videoUrl: (id: string) => `/api/jobs/${id}/video`,
  resultUrl: (id: string) => `/api/jobs/${id}/result`,
  tracksUrl: (id: string) => `/api/jobs/${id}/tracks`,
};
