# The dashboard: a home page of deployments and a fuller deployment page

**Goal.** The human asked on 2026-10-21: "Make the dashboard better". The second request was "Keep React + Vite + TypeScript as decided; build the dashboard as that app" (`docs/product-decisions.md:27`, design spec line 64). Today `gpubox ui` opens on the consent page. A deployment's page holds only the playground. After this slice, a React app serves two screens:
- `/`, the home: the plans waiting for approval come first, each a link to its card on `/approve`. Then comes a **Deployments** table: ID (a link to its page), model, target, state, instance type and region. The last two columns are what it bills now ($/h for the instances running), and any waiting plan.
- `/d/<id>`, the **Overview**: the `gpubox status` lines, the cost so far, and a waiting plan with a link to approve it. It also holds the commands that change it, recent **Events**, a **Logs** tail, and a link to the playground.
- The consent page moves to `/approve` and the playground to `/d/<id>/playground`, static as today. Their move to React is a later slice: consent is the approval path and needs its own review.

Yardstick: Hugging Face Inference Endpoints' endpoint page (Overview, Playground, Analytics, Logs, Settings). We take its list, Overview and Logs.

**Spec references**
- Design spec section 6:
  - lines 247-253: loopback, token, Host and Origin checks, CSP nonce, and no remote assets. Also read and invoke calls only outside an approved apply, and no ARNs or account IDs in the browser.
  - line 261: the dashboard's list, phase timeline, logs, cost so far, receipt and consent page.
  - line 267.
- Design spec section 12's M2 row: "Playwright against real deployments".
- Interfaces doc, line 456 onwards: the `gpubox ui` routes, the CSP at 459, the dashboard's reads at 474-477. The app polls them. SSE stays deferred.

**Global constraints**
- **Security** (builder-security, as policy):
  - Every new route is a `GET` behind the existing `Guard` (token cookie, Host, Origin, Sec-Fetch-Site), the whole app's middleware. So `/assets/` needs the session too: the module script's same-origin fetch carries the SameSite=Strict cookie. The loopback default does not change.
  - No AWS write. The routes (Done) make only `gpubox status`' and `gpubox logs`' reads, and never send `account` or `app_dir`. They escape as the CLI does: `shown()`, and `printable()` then `aws.scrub()`, so no ARNs, account IDs, URLs or `gpubox-*` names.
  - The app renders API strings only as React text (no `dangerouslySetInnerHTML`, `innerHTML`, `eval` or `new Function`: a unit test greps `frontend/src`), builds links as `/d/${encodeURIComponent(id)}`, and sends no POST. The home's `/approve#<id>` links only pick which pending card shows first. The fragment never reaches the server, and the card names its deployment above Approve.
  - The CSP stays `csp(nonce)`: `index.html` goes through `_page()`, and Vite's `html.cspNonce: "{{nonce}}"` puts the placeholder on its module script, stylesheet and `csp-nonce` meta. No inline script or style: a scratch build rendered in Chromium headless shell 1248 under that CSP with no violation.
  - No remote fetch, font or image: system fonts, no `url()` in CSS. The bundle's only URLs are XML namespaces and React's error-decoder text, never fetched.
- **Frontend** (`frontend/`): the smallest React app. Two screens by `location.pathname`, plain `<a href>` links (no router), `useState`/`useEffect` with plain `fetch` (no state library). Exact pins, `package-lock.json` committed, `npm ci --ignore-scripts`. Node >= 22.12 (Vitest 5's floor), only to change the frontend.

  | Package | Version | Licence | Why |
  |---|---|---|---|
  | react, react-dom | 19.3.1 | MIT | the runtime. With scheduler 0.28.0 (MIT), the only JS in the wheel |
  | vite | 8.3.5 | MIT | the build. Its Oxc compiles TSX from tsconfig's `jsx: react-jsx` |
  | vitest, @vitest/coverage-v8 | 5.0.5 | MIT | JS tests and their per-file coverage gate |
  | happy-dom | 21.0.4 | MIT | the DOM the component tests render into (7 dependencies, and jsdom has about 20) |
  | typescript | 7.0.2 | Apache-2.0 | `tsc --noEmit` |
  | @types/react, @types/react-dom | 19.3.0 | MIT | types |

  The dev tree is 64 packages, and none ships. 55 are MIT. 4 are Apache-2.0 (typescript and its binary, detect-libc, expect-type). 2 are MPL-2.0 (lightningcss and its binary, Vite's CSS minifier). One each is BSD-2-Clause (entities), BSD-3-Clause (source-map-js) and ISC (picocolors). Not added: `@vitejs/plugin-react` (dev Fast Refresh only), Testing Library (React's `act` does), shadcn/ui (Tailwind and Radix for one table), assistant-ui, RJSF, react-markdown (later pages), ESLint.
- **The built bundle is committed**, so `pip install` and `uv build` need no Node and run offline. A hatch hook that runs npm needs Node and the registry at every wheel and sdist build. `vite build` writes `src/gpubox/ui/static/app/`: `index.html`, `assets/index-<hash>.{js,css}` (about 220 KB) and `licenses.md` (`build.license`: React's MIT notices, which the minifier drops). Builds are byte-identical. So `make test-frontend` builds again into `build/frontend-app` and `diff -r`s it against the committed `static/app/`. A stale or hand-edited bundle fails there. Review 3 dropped the first design's `SOURCE` hash, which tied only a hash file to `frontend/`. The account-info guard scans the bundle and lockfile too (a scratch build had no 12-digit number or test-account prefix).
- **Tests:**
  - No `unittest.mock`, moto or Stubber. Use the house stand-ins (`tests/stand_in.py`), `tests/helpers.deployed`, real `Emitter` events, and the offline tier, where a real boto3 read refuses as `no-credentials` (as `tests/unit/test_sagemaker_logs_paths.py` relies on).
  - Vitest tests `lib.ts`'s pure functions. It renders the components through React's `createRoot` and `act` in happy-dom. An injected `get` feeds them, a stand-in that answers the interfaces doc's shapes, with no fetch or module mocks. It runs `api.ts` against a real `node:http` server on 127.0.0.1. The committed bundle runs in headless Chromium over CDP (`test_ui_browser.py`), served by the real `UiServer`.
  - Coverage per file is >= 95% lines and functions (the human's rule). Python's covgate checks that. Over `frontend/src/**/*.{ts,tsx}` (tests excluded), Vitest's `coverage: {enabled: true, provider: "v8", thresholds: {lines: 95, functions: 95, perFile: true}}` checks it. So `test-frontend` and the build fail below it. A scratch run passed at 100%, and failed a file holding an untested function. `make lint` and `make test` pass before each commit.
  - The one real-AWS check is Task 5's T2, run last and serially.

---

## Done (82ea041, 264ff58): the JSON routes

GET only, behind the Guard, each through `_answer` (a `GpuboxError` to `_invoke_error`, anything else `_internal`). The shapes are in the interfaces doc 6.3 (lines 474-477):
- `/api/deployments`: `cli.ls_doc` as `{v, deployments: [{id, target, model, app, state, region, instance_type, price_per_hour, awaiting_approval: [{command, expires_at}]}]}`, strings `shown()`, the rate from the last plan (null when it doesn't read).
- `/api/d/<id>/status`: `{v, deployment, target, state, region, instance_type, price_per_hour, copies, instances, lines, cost}`, never `--serving`. `lines` are `cli.status_lines`, scrubbed. `cost` is `{usd, endpoint_hours, final}`, or null for a training run or a live Bedrock deployment.
- `/api/d/<id>/events`: `{v, lines, more}`, the newest 50 `events.render` lines, scrubbed, oldest first.
- `/api/d/<id>/logs`: `{v, from, lines, more}`, the last 30 minutes' newest 200 lines as `cli.log_line` prints them, scrubbed. Bedrock is 403 `not-for-bedrock`, nothing in the cloud 404 `not-deployed`.

Review 1's rulings (264ff58): a log line is cut at 2,000 characters with `...`. A removed Bedrock deployment's cost is its receipt's token-priced `usd`. `_cost` takes the target from the status doc. `gpubox logs` and `/logs` share `cli.log_line`. The last ruling is the docs wording. Finding 4 (a real `/logs` 200, and no account ID in any response) is Task 5's T2. Tests: `tests/integration/local/test_ui_dashboard.py`, with `tests/stand_in.StatusTarget`.

## Task 3: the app, how it's served, and the home (`/`)

**`frontend/`**
- `package.json` (private, `"type": "module"`, `engines.node >=22.12`): `test` is `vitest run`, `build` `tsc --noEmit && vitest run && vite build`.
- `tsconfig.json` (`strict`, `jsx: react-jsx`, `moduleResolution: bundler`, `noEmit`). `vite.config.ts` (`vitest/config`): `html.cspNonce: "{{nonce}}"`, `build.outDir: "../src/gpubox/ui/static/app"`, `emptyOutDir: true`, `build.license: {fileName: "licenses.md"}`, `test.environment: "node"` (component tests: `// @vitest-environment happy-dom`), the coverage gate with `reportsDirectory: "../build/frontend-coverage"` (git-ignored, unhashed). `index.html`: `<title>gpubox</title>` and `#root`.
- `src/main.tsx`: renders `App` with `location.pathname` and `api.get`, and holds no function of its own. `src/App.tsx`: `/` is `Home`, `/d/<id>` `Overview` (Task 4), else "Not found", under a header of `gpubox` (to `/`) and `Approvals` (to `/approve`). Both screens take `get` as a prop.
- `src/api.ts`: `get(path)` is `fetch(path)`. A non-OK answer throws its `error.cause` and `error.fix` (every route's `{error}`).
- `src/lib.ts`, pure:
  - `rateNow(s)`: `""` without a live status, `"per token"` for Bedrock, `"rate unknown"` when the price isn't an object, else `$${+(s.instances.current * s.price_per_hour.usd).toFixed(4)}/h` (`"$0/h"` at 0 instances).
  - `stateText(row, s)`: the live state, else the index's, with `", <command> waiting for approval"` per waiting plan.
  - `waiting(rows)`: every row's `awaiting_approval` as `{id, command, expires_at}`, soonest expiry first.
- `src/Home.tsx`:
  - "Waiting for approval", shown when `waiting(rows)` isn't empty: "<command> for <id>, until <expires_at>", each a link to its card, `/approve#<encoded id>`.
  - The table: ID (a link to `/d/<encoded id>`), Model, Target, State, Instance, Now, Region. Empty table: "No deployments yet: ask your coding agent to deploy a model." A Refresh button and a `role="status"` message.
  - `/api/deployments` every 10 s (offline). `/api/d/<id>/status` on open and on Refresh for rows neither `deleted` nor `initialized`, one at a time. An error's cause goes in the State cell.
- `src/app.css`: a system font stack, no `url()`. `.gitignore`: `node_modules/`.

**`src/gpubox/ui/server.py`** (`build_app`)
- Read `static/app/index.html` and each `static/app/assets/*` into memory at start, as the two pages are. `ASSET_TYPES = {".js": "text/javascript", ".css": "text/css"}`.
- Routes:
  - `/` and `/d/{deployment}` are `_page(app_page)`, the second after `deployment_view`'s `unknown-deployment` check. The token exchange does not change.
  - `/approve` is `_page(consent_page)`. `/d/{deployment}/playground` is `deployment_view` (playground.html's `pathname.split("/")[2]` still reads the ID).
  - `/assets/{name}`: a dict lookup of the read bytes, with their type, else 404 `not-found`, so no request path reaches the filesystem. Not `StaticFiles`: its types come from the OS's mimetypes table (Windows can say `text/plain` for `.js`, which `nosniff` blocks).
- `cli._playground_links` prints `/d/<id>/playground`. In consent.html and playground.html the `gpubox` header links to `/`, and the playground adds "Overview" (`/d/<id>`).
- consent.html, pure block: `firstPlan(pending, want)` prefers the pending plan of deployment `want`, `decodeURIComponent(location.hash.slice(1))`, else the first as today. One plan per deployment can wait (a newer one supersedes it), so the ID names one card. Nothing else in the two pages changes.

**Still leading to a waiting plan** (checked): the launch link and the token exchange land on the home, waiting plans first. The skill pack (`SKILL.md` lines 51, 105) and the CLI's needs-approval text name `gpubox ui`, not a path. Only README line 103 ("opens the local page where you approve") and the interfaces doc's lines 460 and 464 put consent at `/` (Task 5).

**Makefile** (`FRONTEND := npm --prefix frontend`, and `help` lists the new targets)
- `setup` adds `$(FRONTEND) ci --ignore-scripts`, online once beside `uv sync`. `clean-install` also removes `frontend/node_modules`.
- `frontend`: that `ci`, then `$(FRONTEND) run build`. Run it after any change under `frontend/` and commit the bundle with it. Restart `gpubox ui` to see it.
- `test-frontend`: `$(FRONTEND) run build -- --outDir ../build/frontend-app` (tsc, the Vitest gate and vite, offline, about a second), then `diff -r build/frontend-app src/gpubox/ui/static/app`. `test` runs it. `lint` does not change.

**Tests**
- Vitest:
  - `lib.test.ts`: `rateNow` gives `"$0.204/h"`, `"$0/h"`, `"per token"`, `"rate unknown"` and `""`. `stateText` gives `"serving, deploy waiting for approval"`. The test also checks `waiting`'s order.
  - `api.test.ts`: a loopback `node:http` server's 200 JSON comes back, and its 401 `{error}` throws `"<cause>: <fix>"`.
  - `Home.test.tsx`: a row with `PAYLOAD` in model and app shows it as text, with no `img` element. The link is `/d/<encoded id>`, and the waiting link is `/approve#<encoded id>`. Refresh reads again. A status error's cause fills the State cell. The test also checks the empty table's line, and that unmount clears the timer.
  - `App.test.tsx`: each path's screen. `main.test.tsx`: at `/nope` the entry renders "Not found" into `#root`, calling no `get`.
- `test_ui_pages_js.py`: `firstPlan` with and without a matching `want`.
- `tests/unit/test_frontend_bundle.py`:
  - `frontend/src` holds none of `dangerouslySetInnerHTML`, `innerHTML`, `insertAdjacentHTML`, `document.write`, `eval(`, `new Function`, `http://`, `https://`.
  - `index.html` has no inline script, and every script and link carries `nonce="{{nonce}}"`. Neither it nor the CSS holds `http` or `url(`. Every asset's suffix is in `ASSET_TYPES`, and `licenses.md` names react and react-dom.
- `test_ui_dashboard.py::test_the_app_and_its_assets_need_the_session`, over `/`, `/approve`, `/d/<DEP>`, `/d/<DEP>/playground` and each asset: no cookie gives 401 `no-session`, a foreign Host 403 `bad-host`. With the session, the app page's CSP is `csp(<its nonce>)`, and its tags carry that nonce. An asset is 200 with its type and `nosniff`. `/assets/../server.py`, an unknown asset and `/d/<unknown>` are 404.
- `test_ui_browser.py::test_the_home_lists_deployments_and_runs_no_planted_markup`:
  - Setup: two deployments whose model and app hold `PAYLOAD`, a pending plan, and `StatusTarget` serving one instance. Log in through the redirect file and wait for the live state.
  - `pwned` is null and the payload shows as text. The link is `/d/<DEP>`, Now is `$0.204/h`, the State cell names the waiting deploy, and the waiting link is `/approve#<DEP>`.
  - With two plans waiting, `/approve#<the second>` shows the second's card.
  - The body's font is app.css's, so the stylesheet loaded under the nonce.
- **The moved pages' tests**, paths only. In `test_ui_browser.py` the login tests read the home's title. The four consent `_visit`s open `/approve` after the login (a new `then` URL), and the `_editor` calls open `/d/<DEP>/playground`. The same change covers `test_ui_proxy.py`, `test_ui.py`, `test_cli_sagemaker.py`, `test_cli_paths.py` and `test_t2_e2e_cli.py` (`rg '/d/\{|get\("/"' tests`).

## Task 4: the Overview (`/d/<id>`)

**`frontend/src/lib.ts`**
- `costLine(cost)`: `null` gives `""`. `final` gives `"Cost: at most $X (the receipt of its down)"`. A null `usd` gives `"Cost: rate unknown, N endpoint hours so far"`. Anything else gives `"Cost so far: at most $X (N endpoint hours; an upper bound, like gpubox down's receipt: time at zero copies isn't subtracted)"`.
- `commandsFor(dep, target, state)`: `deleted` gives `[]`, `bedrock` gives `status` and `down`, anything else `status`, `logs --since 1h`, `stop`, `start` and `down`, each as `gpubox <verb> -d <dep>`.
- `waitingLine(row)`: `"A deploy plan waits for your approval."` or `""`.

**`frontend/src/Overview.tsx`**
- The status lines go in a `pre`, then the cost line, then the waiting line with a link to `/approve#<id>`. The commands go in a selectable `pre` with this text: "To change it, ask your coding agent or run one of these in your terminal. Each files a plan you approve under Approvals."
- A Refresh button, and "Open the playground" (`/d/<id>/playground`).
- Events: the last 50, with a note when `more`.
- Logs: a "Load the last 30 minutes" button. They load on click only (a CloudWatch read the person asks for), with a note pointing to `gpubox logs -d <id> --since 2h`.
- On open: `/api/d/<id>/status` and `/api/deployments` (its row gives `awaiting_approval` and the target). Status re-reads every 30 s and on Refresh, and events every 5 s (an offline read). An error's cause and fix replace the status lines.

**Tests**
- Vitest: every branch of `costLine`, `commandsFor` and `waitingLine`. `Overview.test.tsx` (happy-dom, a stand-in `get` with the four routes' shapes) checks the rest. `PAYLOAD` in a status line and an event shows as text. Refresh and Load read again. A status error's cause and fix replace the lines. A logs error fills the note. Unmount clears the timers.
- `test_ui_browser.py::test_the_overview_shows_status_events_and_logs_as_text`:
  - Setup: `deployed(DEP)`, `StatusTarget` with `SHORT` in `fix`, a `failed` event with `PAYLOAD` in its cause, and a pending plan.
  - Open `/d/<DEP>` and click Load. `pwned` is null and both payloads show as text.
  - The cost line starts with `"Cost so far: at most $"`. The waiting line shows with its link. The commands hold `gpubox down -d <DEP>`. The logs note shows the offline `no-credentials` cause. The playground link is `/d/<DEP>/playground`.

## Task 5: the browser helpers, the T2, and the docs

**`tests/browser.py`** (new, shared like `tests/ui_client.py`, so a T2 needn't import a local test file): `test_ui_browser.py`'s `CACHE`, `_shell`, `SHELL`, `needs_chromium`, `_above_4`, `Chromium`, `_visit` and `_editor` (as `visit` and `editor`) and `EDITOR`, imported back there.

**`tests/integration/aws/test_t2_dashboard.py`**:
- Docstring cost: one ml.c6i.xlarge for about 20 minutes, about $0.07. `@pytest.mark.aws`, the shared lock and one instance, as `test_t2_lifecycle.py`. It applies directly (no consent re-render), so it isn't `aws_exclusive`.
- `test_the_dashboard_shows_a_real_deployment(t2, approve_plan, tmp_path)`:
  1. Setup: `t2.init_hero("dash")`, `doc = harness.plan("deploy", app_dir)`, `prefixes = harness.blob_prefixes(doc)`, `sm.apply(doc, approve_plan(doc), harness.emitter(dep))`.
  2. With `harness.proxy() as srv` and `c = harness.page(srv)`, open through the down:
     - The `/api/deployments` row is serving, at ml.c6i.xlarge, in `harness.REGION`.
     - `/status` has `copies.current >= 1` and `instances.current >= 1`, `cost.usd > 0` and `final` False.
     - `/events` holds `ready` `succeeded`. `/logs` answers 200 with the container's start lines.
     - No response, `/` and `/d/<dep>` included, holds `harness.ACCOUNT`, `arn:aws` or `gpubox-<dep>` (review finding 4).
  3. The browser. The test fails, not skips, without the headless shell in `~/.cache/ms-playwright`.
     - `visit` reads the home row once its live state fills: `serving`, and a nonzero Now.
     - `visit` with `then` `/d/<dep>` clicks Load: the first status line starts with `"<dep>: serving"`, the cost line has `"at most $"`, and the logs aren't empty.
     - `editor` opens `/d/<dep>/playground`, and its `after` clicks `Send`: the reply holds the hero's `entities`.
  4. The down: `down = harness.plan("down", app_dir)`, `rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]`.
     - `rec["leftovers"] == []` and `t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []`.
     - `/status` is then `deleted`, with `cost.usd == rec["usd_upper_bound"]` and `final` True.
  5. `finally: assert t2.reap(dep) == []`.
- Run it last, serially: `make coverage-rerun T=tests/integration/aws/test_t2_dashboard.py`, `make coverage-finish`, then the verify sweep.

**Docs**
- Interfaces doc 6.3: line 460's consent page is `GET /approve` (with `#<id>` picking its card). Line 464's exchange moves to `/`, the home. Line 465's `/d/<id>` is the Overview, and the playground is `/d/<id>/playground`. Add `/assets/<name>` and the app's CSP (the consent page's). README line 103: `gpubox ui` opens the dashboard, which lists waiting plans first, each linking to its card.
- `docs/product-decisions.md`, publish checklist: the frontend's dependency licences (the table and dev tree above), for the human's review at publish.
- `docs/verification.md`: Node >= 22.12, `make frontend`, the T2 and its cost, and `tests/browser.py` beside the line-183 Chromium note.
- Design spec line 64: the home and Overview are the app, and the other two pages come later. Also lines 261 and 267: what the dashboard shows, shipped in M2.

**Acceptance.** `make lint`, `make test` and `make covgate` (with the T2 data) are green, and one T2 pass leaves nothing in the account.

---

## Left out
- **Analytics** (request counts, latency, tokens): CloudWatch metric reads and charts. The page never calls `status --serving`, whose traffic keeps a copy from scaling to zero.
- **Actions** (stop, start, down, scale, settings): they change AWS, so they stay CLI plus consent. The page shows the commands.
- **Live follow and SSE**: a 30-minute tail on demand. `gpubox logs --follow` covers more.
- **Bedrock cost so far**: it needs token metrics on every poll. Down's receipt prices it.
- **A `recommend` view**: it plans a new deployment. `--benchmark` sends gated traffic.
- **The consent page and playground in React**, with shadcn/ui, assistant-ui, RJSF and react-markdown: a later slice.
- **A Vite dev server**: it sits outside the Guard and has no session cookie. Rebuild and restart `gpubox ui` instead.
- Search and filters, EKS (M4), quotas (`gpubox doctor`), audit history beyond the events tail, Hub model cards (no remote assets).

## Decisions for the human
1. **Licences**, the human's review at publish: the wheel ships React, react-dom and scheduler (MIT), notices in `static/app/licenses.md`.
2. **Defaults taken (say if any is wrong):**
   - The home reads each live deployment's status on open and on Refresh. Each read is an AssumeRole, DescribeStacks and a few Describes, all free.
   - The Overview re-reads status every 30 s while it is open.
