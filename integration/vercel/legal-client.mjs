// Browser helper: keeps a short-lived access token in memory only.
export function createLegalClient({ sessionUrl = "/api/legal-session", fetchImpl = fetch } = {}) {
  let session = null;
  let expiresAt = 0;
  let opening = null;
  let epoch = 0;

  async function connect() {
    if (session && Date.now() < expiresAt) return session;
    if (!opening) {
      const currentEpoch = epoch;
      opening = (async () => {
        const response = await fetchImpl(sessionUrl, {
          method: "POST", credentials: "same-origin", cache: "no-store",
        });
        if (!response.ok) throw new Error("Please sign in or retry the legal service.");
        const value = await response.json();
        if (epoch !== currentEpoch) throw new Error("Legal session was closed.");
        session = value;
        expiresAt = Date.now() + (value.expires_in - 30) * 1000;
        return session;
      })().finally(() => { opening = null; });
    }
    return opening;
  }

  async function request(path, options = {}) {
    if (!path.startsWith("/") || path.startsWith("//") || path.includes("\\")) {
      throw new Error("Use an API-relative path");
    }
    const active = await connect();
    const url = new URL(path, active.api_url);
    if (url.origin !== new URL(active.api_url).origin) throw new Error("Invalid API origin");
    const headers = new Headers(options.headers);
    headers.set("Authorization", `Bearer ${active.access_token}`);
    // FormData retains its multipart boundary; callers set JSON content type themselves.
    return fetchImpl(url, { ...options, headers, credentials: "omit", cache: "no-store" });
  }

  async function logout() {
    epoch += 1;
    const previous = session;
    session = null; expiresAt = 0;
    if (previous) {
      const response = await fetchImpl(new URL("/logout", previous.api_url), {
        method: "POST", headers: { Authorization: `Bearer ${previous.access_token}` },
        credentials: "omit", cache: "no-store",
      });
      if (!response.ok && response.status !== 401) throw new Error("Legal session revocation failed.");
    }
  }
  return { request, logout };
}
