import assert from "node:assert/strict";
import { createHmac } from "node:crypto";
import test from "node:test";
import { createLegalSessionHandler } from "../integration/vercel/legal-session.mjs";
import { createLegalClient } from "../integration/vercel/legal-client.mjs";

const env = { WEBSITE_ORIGIN: "https://www.example.com", LEGAL_AI_API_URL: "https://legal.example.com", WEBSITE_AUTH_SECRET: "x".repeat(48) };
const req = () => new Request("https://www.example.com/api/legal-session", { method: "POST", headers: { origin: env.WEBSITE_ORIGIN } });

test("website adapter refuses anonymous sessions and cross-origin requests", async () => {
  const handler = createLegalSessionHandler({ authenticate: async () => null, env });
  assert.equal((await handler(req())).status, 401);
  assert.equal((await handler(new Request(req().url, { method: "POST" }))).status, 403);
});

test("signs verified subject and strips refresh tokens", async () => {
  const handler = createLegalSessionHandler({ authenticate: async () => ({ id: "verified-user" }), env,
    fetchImpl: async (url, options) => {
      assert.equal(url.href, "https://legal.example.com/auth/website-token");
      const { assertion } = JSON.parse(options.body);
      const [header, payload, signature] = assertion.split(".");
      assert.equal(signature, createHmac("sha256", env.WEBSITE_AUTH_SECRET).update(`${header}.${payload}`).digest("base64url"));
      const claims = JSON.parse(Buffer.from(payload, "base64url"));
      assert.equal(claims.sub, "verified-user"); assert.equal(claims.exp - claims.iat, 60);
      return Response.json({ access_token: "access-only", refresh_token: "never-expose" });
    },
  });
  const response = await handler(req());
  assert.equal(response.headers.get("cache-control"), "no-store");
  const data = await response.json();
  assert.equal(data.access_token, "access-only"); assert.equal(data.refresh_token, undefined);
});

test("browser uploads directly with bearer and revokes on logout", async () => {
  const calls = [];
  const client = createLegalClient({ fetchImpl: async (url, options) => {
    calls.push({ url: String(url), options });
    if (String(url) === "/api/legal-session") return Response.json({ api_url: env.LEGAL_AI_API_URL, access_token: "short-lived", expires_in: 300 });
    return Response.json({ status: "ok" });
  } });
  const form = new FormData(); form.append("session_id", "session-a");
  await client.request("/upload/async", { method: "POST", body: form });
  assert.equal(calls[1].url, "https://legal.example.com/upload/async");
  assert.equal(calls[1].options.headers.get("authorization"), "Bearer short-lived");
  assert.equal(calls[1].options.headers.has("content-type"), false);
  await assert.rejects(client.request("//attacker.example.com"));
  await client.logout();
  assert.equal(calls.at(-1).url, "https://legal.example.com/logout");
});
