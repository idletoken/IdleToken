// Local API transport shared by chat and service status.
export interface ClusterApi {
  baseUrl: string;
  status: "offline" | "starting" | "online";
}
