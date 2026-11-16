// Local failure alerts through the installed Pi client, with a separate automation identity. -- PI/OpenAI
import { homedir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [recipient, text] = process.argv.slice(2);
const modulePath = process.env.PI_INTERCOM_CLIENT ?? join(homedir(), ".pi/agent/npm/node_modules/pi-intercom/broker/client.ts");
const { IntercomClient } = await import(pathToFileURL(modulePath).href);
const client = new IntercomClient();
const now = Date.now();
await client.connect({ name: "smoke-handoff", cwd: process.cwd(), model: "automation", pid: process.pid,
  startedAt: now, lastActivity: now, status: "notifying" });
try {
  const peers = (await client.listSessions()).filter((p) => p.name === recipient && p.cwd === process.cwd());
  if (peers.length !== 1) throw new Error(`Expected one live ${recipient} in ${process.cwd()}, found ${peers.length}`);
  const result = await client.send(peers[0].id, { text });
  if (!result.delivered) throw new Error(`Intercom delivery failed: ${JSON.stringify(result)}`);
  console.log(`INTERCOM_DELIVERED ${JSON.stringify(result)}`);
} finally {
  await client.disconnect();
}
