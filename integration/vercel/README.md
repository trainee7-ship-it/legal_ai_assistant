# Vercel Node.js website integration

The Python backend runs on a separate Docker host. The existing website stays on Vercel.
No additional npm packages are required by these two helpers.

1. Copy `legal-session.mjs` to the website's **server-only** `lib/legal-session.mjs`.
2. Copy `legal-client.mjs` to its frontend source, e.g. `lib/legal-client.mjs`.
3. Add these Vercel project environment variables, then redeploy:

```dotenv
LEGAL_AI_API_URL=https://legal-api.yourwebsite.com
WEBSITE_ORIGIN=https://www.yourwebsite.com
WEBSITE_AUTH_SECRET=<same distinct random secret as the Python service>
WEBSITE_AUTH_ISSUER=main-website
WEBSITE_AUTH_AUDIENCE=legal-ai
```

Never put the signing secret in `NEXT_PUBLIC_*`, `VITE_*`, browser code or a response.
Use separate secrets/DBs for preview deployments; do not allow every `*.vercel.app` origin.

## Connect the existing website login

Create `api/legal-session.mjs` in a plain Vercel Node.js project:

```js
import { createLegalSessionHandler } from '../lib/legal-session.mjs';
import { verifyExistingSession } from '../lib/your-existing-auth.mjs';

const handler = createLegalSessionHandler({
  authenticate: async (request) => {
    const user = await verifyExistingSession(request);
    return user ? { id: String(user.id) } : null;
  },
});
export default { fetch: handler };
```

`verifyExistingSession` is the ONE adapter you must replace with your actual login
system (Auth.js, Clerk, Firebase Admin, your database session, etc.). It must verify
the session server-side and return a stable account ID. Do not take a user ID from
JSON, a URL, an unsigned cookie or a custom header. The website repo/auth system
was not supplied, so this adapter cannot be wired from the Python repository.

If the website uses Next.js App Router, put the equivalent entry point in
`app/api/legal-session/route.js` instead:

```js
import { createLegalSessionHandler } from '@/lib/legal-session.mjs';
import { auth } from '@/auth'; // Replace with YOUR installed auth/session verifier.
export const runtime = 'nodejs';
export const POST = createLegalSessionHandler({
  authenticate: async () => {
    const session = await auth();
    return session?.user?.id ? { id: String(session.user.id) } : null;
  },
});
```

These are adapter examples, not a replacement login system. Add this endpoint's
rate limit to your existing website middleware. It accepts POST from WEBSITE_ORIGIN
only and returns no-store responses. Each signed assertion expires within 60 seconds
and can be exchanged once. Website roles/email are never used to select an admin.

## Browser usage

Create one client per signed-in website session/component lifetime:

```js
import { createLegalClient } from './lib/legal-client.mjs';
const legal = createLegalClient();
const response = await legal.request('/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ question: 'Explain the process', session_id: crypto.randomUUID() }),
});
if (!response.ok) throw new Error('Chat failed');
const answer = await response.json();
```

Keep `session_id` stable for one conversation; generate a NEW ID for a new chat.
The API uses its verified token identity, not a request's `user_id`, for ownership.

Upload files directly to the Python API, bypassing Vercel function body limits:

```js
const form = new FormData();
form.append('file', selectedFile);
form.append('session_id', conversationId);
const response = await legal.request('/upload/async', { method: 'POST', body: form });
const job = await response.json();
// Poll GET /upload/jobs/{job.job_id}?session_id=... until completed/failed.
```

Do not manually set FormData's Content-Type. The browser supplies its boundary.
For streaming, POST `/chat/stream` and consume `response.body` as SSE; token events
are followed by a `done` event containing the final structured ChatResponse.
Abort fetch when the user stops generation. Do not parse SSE as a single JSON response.

For a download, use `legal.request(artifact.download_path)`, check `response.ok`,
then save `await response.blob()` with an object URL. A normal unauthenticated
anchor cannot send a bearer header. Follow the response Content-Disposition filename.

The client holds a 5-minute access token **in memory**, obtains a new token via
the website's verified session when needed, and never gets a refresh token.
It does not automatically retry failed mutations (avoids duplicate drafts/uploads).
On 401 show session expiry and let the user retry after establishing a new client.

Call `await legal.logout()` as part of website sign-out/account switching, BEFORE
destroying the website session; then clear displayed chats, documents and history.
This revokes the short-lived access token. Without this call, an already issued
token remains valid for at most five minutes. Destroy/recreate the client on user
switch; do not share a singleton across server-side users.

## Main endpoints

| Action | Endpoint |
|---|---|
| Website identity exchange (server only) | POST `/auth/website-token` |
| Chat / SSE | POST `/chat`, POST `/chat/stream` |
| Upload asynchronously | POST `/upload/async` |
| Poll / cancel / retry upload | GET `/upload/jobs/{id}`, POST `/upload/jobs/{id}/cancel`, POST `/upload/jobs/{id}/retry` |
| List / select documents | GET `/documents`, POST `/documents/active` |
| Conversation history | GET `/history?session_id=...` |
| Erase account data | DELETE `/me/data` |
| End chatbot session | POST `/logout` |

Use the generated OpenAPI schema in local development for complete request schemas.
Do not publish the testing frontend, admin APIs or OpenAPI docs to website visitors.

References checked for this integration:
- https://vercel.com/docs/functions/runtimes/node-js
- https://vercel.com/docs/functions/limitations
- https://pyjwt.readthedocs.io/en/latest/usage.html
