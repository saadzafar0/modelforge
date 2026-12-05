# ModelForge frontend

The Next.js app provides the Datasets, Training, Models, Predictions, and
Monitoring screens. FastAPI handles CSV parsing, validation, training,
inference, and monitoring.

For the full local stack, run `docker compose up --build` from the repository
root and open [localhost:3000](http://localhost:3000).

For frontend development with Node.js 24 or newer, start the [FastAPI
backend](../backend/README.md) and run these commands in this directory:

```bash
npm ci
npm run dev
```

The Next.js server forwards browser requests under `/api` to
`MODELFORGE_API_URL`, which defaults to `http://127.0.0.1:8000`. This setting
is server-side and can be changed at runtime. Use `npm run lint`,
`npm run typecheck`, and `npm run build` to verify changes.
