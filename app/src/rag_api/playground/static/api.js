// Calls to the playground API. The session is a cookie this script cannot read.

export class SignedOut extends Error {}

function detailOf(data, status) {
  const detail = data && data.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
  return `The server answered ${status}`;
}

export async function api(path, { method = "GET", body, params } = {}) {
  const query = params ? `?${new URLSearchParams(params)}` : "";
  let response;
  try {
    response = await fetch(`api/${path}${query}`, {
      method,
      headers: { "X-Playground": "1", ...(body ? { "Content-Type": "application/json" } : {}) },
      body: body ? JSON.stringify(body) : undefined,
      credentials: "same-origin",
      cache: "no-store",
    });
  } catch {
    throw new Error("The server did not answer. Check your connection and try again.");
  }
  const json = (response.headers.get("content-type") || "").includes("json");
  const data = json ? await response.json() : await response.text();
  if (response.status === 401 && path !== "session") throw new SignedOut("Your sign-in has ended");
  if (!response.ok) throw new Error(detailOf(json ? data : null, response.status));
  return data;
}

// An output exactly as it is stored (the JSON download is not shortened).
export async function rawOutput(job, index, kind) {
  const response = await fetch(`api/jobs/${job}/files/${index}/${kind}?download=true`, {
    credentials: "same-origin",
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`The server answered ${response.status}`);
  return response.text();
}
