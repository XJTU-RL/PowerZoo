// 共享同一设备执行、机械组及到账时钟契约的协议。
export const isDeviceProtocol = (protocol) =>
  protocol === "r59" || protocol === "r510";
export const hasTerminal = (protocol) =>
  protocol === "r57" || isDeviceProtocol(protocol);
