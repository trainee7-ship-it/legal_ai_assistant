// SERVER ONLY. Copy into your Node.js website's lib/ directory, outside public/.
import { createHmac, randomUUID } from "node:crypto";

export function createLegalSessionHandler({ authenticate, env = process.env, fetchImpl = fetch }) {
  if (typeof authenticate !== "function") throw new Error("A website session verifier is required");
  return async function legalSession(request) {
    const respond = (body, status = 200) => Response.json(body, {
      status, headers: { "Cache-Control": "no-store", "Pragma": "no-cache" },
    });
    if (request.method !== "POST") return respond({ error: "Method not allowed" }, 405);
    const origin = request.headers.get("origin");
    if (!env.WEBSITE_ORIGIN || origin !== new URL(env.WEBSITE_ORIGIN).origin) {
      return respond({ error: "Forbidden origin" }, 403);
    }
    // authenticate() MUST verify your existing cookie/session server-side.
    // Never return an ID taken directly from a request body, query or header.
    const user = await authenticate(request);
    if (!user || typeof user.id !== "string" || !user.id) {
      return respond({ error: "Sign in on the main website" }, 401);
    }
    if (!env.WEBSITE_AUTH_SECRET || env.WEBSITE_AUTH_SECRET.length < 32) {
      return respond({ error: "Legal service is not configured" }, 503);
    }
    let base;
    try {
      base = new URL(env.LEGAL_AI_API_URL);
      if (base.protocol !== "https:" || base.pathname !== "/" || base.search || base.hash || base.username) {
        throw new Error("Use an HTTPS API origin");
      }
    } catch { return respond({ error: "Legal API URL is not configured" }, 503); }
    const now = Math.floor(Date.now() / 1000);
    const encode = (value) => Buffer.from(JSON.stringify(value)).toString("base64url");
    const unsigned = `${encode({ alg: "HS256", typ: "JWT" })}.${encode({
      iss: env.WEBSITE_AUTH_ISSUER || "main-website",
      aud: env.WEBSITE_AUTH_AUDIENCE || "legal-ai",
      sub: user.id, iat: now, exp: now + 60, jti: randomUUID(),
    })}`;
    const assertion = `${unsigned}.${createHmac("sha256", env.WEBSITE_AUTH_SECRET).update(unsigned).digest("base64url")}`;
    try {
      const upstream = await fetchImpl(new URL("/auth/website-token", base), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ assertion }), signal: AbortSignal.timeout(15_000), cache: "no-store",
      });
      if (!upstream.ok) return respond({ error: "Legal session could not be opened" }, 502);
      const tokens = await upstream.json();
      // Refresh token and the signing secret are NEVER returned to the browser.
      return respond({ api_url: base.origin, access_token: tokens.access_token, expires_in: 300 });
    } catch { return respond({ error: "Legal service is temporarily unavailable" }, 503); }
  };
}
