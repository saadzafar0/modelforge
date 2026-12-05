type Context = { params: Promise<{ path: string[] }> };

const publicResources = new Set(["live", "health", "datasets", "jobs", "models", "predict", "monitoring"]);

async function forward(request: Request, context: Context) {
  const { path } = await context.params;
  if (!publicResources.has(path[0]) || path.some((segment) => !/^[a-z0-9-]+$/.test(segment))) {
    return Response.json({ detail: "Endpoint not found." }, { status: 404 });
  }

  const backend = process.env.MODELFORGE_API_URL || "http://127.0.0.1:8000";
  const url = new URL("/" + path.join("/"), backend);
  url.search = new URL(request.url).search;

  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  const options: RequestInit & { duplex: "half" } = {
    method: request.method,
    headers,
    body: request.body,
    duplex: "half",
    cache: "no-store",
    redirect: "manual",
    signal: AbortSignal.any([request.signal, AbortSignal.timeout(60_000)]),
  };

  try {
    const result = await fetch(url, options);
    return new Response(result.body, {
      status: result.status,
      headers: { "Content-Type": result.headers.get("content-type") || "application/json" },
    });
  } catch {
    return Response.json({ detail: "The ModelForge API is unavailable. Check that FastAPI is running." }, { status: 502 });
  }
}

export const GET = forward;
export const POST = forward;
