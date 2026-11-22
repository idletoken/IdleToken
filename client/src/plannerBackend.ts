import type { NodeBackend } from "./models";

/** The backend facts the roster would need to prove before one shared backend
 * may be serialized for every node. The field is intentionally optional:
 * current/older rosters do not publish it, and absence must stay unknown. */
export interface BackendRosterPeer {
  self: boolean;
  backend?: NodeBackend;
}

/**
 * Return one backend only when the roster proves that every member uses the
 * same backend as this machine. `plannerNodesSpec` currently serializes one
 * backend for the whole roster, so a missing report or a mixed CUDA/Metal
 * cluster must use UNKNOWN rather than copying the local OS onto remote nodes.
 */
export function plannerBackendForRoster(
  localBackend: NodeBackend,
  peers: readonly BackendRosterPeer[],
): NodeBackend {
  if (localBackend === "unknown" || peers.length === 0) return "unknown";

  let sawSelf = false;
  for (const peer of peers) {
    if (peer.self) {
      // A malformed roster with two local identities is not proof. A future
      // explicit self report must agree with the backend derived locally.
      if (sawSelf || (peer.backend !== undefined &&
          peer.backend !== "unknown" && peer.backend !== localBackend)) {
        return "unknown";
      }
      sawSelf = true;
      continue;
    }
    if (peer.backend !== localBackend) return "unknown";
  }
  return sawSelf ? localBackend : "unknown";
}
