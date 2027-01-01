import type { Lang } from "./i18n";
import type { DeploymentPreview } from "./deploymentState";
import { fmtDeficit } from "./format.ts";

export function spaceMessage(lang: Lang, { gap, volumeGaps: parts }: Pick<DeploymentPreview, "gap" | "volumeGaps">) {
  const zh = lang === "zh";
  if (parts && Array.isArray(parts.mounted)) {
    const sizes = [parts.model, parts.data, ...parts.mounted];
    if (sizes.every(n => Number.isSafeInteger(n) && n >= 0) &&
        sizes.reduce((sum, n) => sum + n, 0) === gap && gap > 0) {
      const targets = [];
      if (parts.model) targets.push(zh ? "在模型目录所在盘腾出 " + fmtDeficit(parts.model)
        : fmtDeficit(parts.model) + " on the model drive");
      if (parts.data) targets.push(zh ? "在应用数据所在盘腾出 " + fmtDeficit(parts.data)
        : fmtDeficit(parts.data) + " on the app data drive");
      for (const bytes of parts.mounted) {
        if (bytes) targets.push(zh ? "在模型子目录所在盘腾出 " + fmtDeficit(bytes)
          : fmtDeficit(bytes) + " on the drive mounted inside the model folder");
      }
      return zh ? "请" + targets.join("，") + "，然后刷新。"
        : "Free " + targets.join(" and ") + ", then refresh.";
    }
  }
  return zh ? "请再腾出 " + fmtDeficit(gap) + " 磁盘空间后刷新。"
    : "Free another " + fmtDeficit(gap) + " of disk space, then refresh.";
}

// Only trusted translations reach the desktop. Supervisor and adapter messages
// can contain internal paths, executable names, diagnostic codes or versions.
export function localMessage(lang: Lang, failure: unknown, phase: "inspect" | "start" | "download" | "stop" | "settings" | "cancel" | "blocked" | "probe" = "inspect") {
  const tr = (en: string, zh: string) => lang === "zh" ? zh : en;
  const code = String(failure instanceof Error ? failure.message : failure).toUpperCase();
  if (code === "SETTINGS_NEWER")
    return tr("Update IdleToken to use these settings. Your saved limits and model folder are unchanged.",
      "设置来自更新版本，请升级 IdleToken 后再启动。已保存的资源上限和模型目录未更改。");
  if (code === "SETTINGS_REVIEW")
    return tr("Couldn't read your settings. Restore a backup in Settings or review and save your local preferences before starting.",
      "原设置无法读取。请在设置中恢复备份，或核对并保存本机配置后再启动。");
  if (code === "PREFERENCES_CHANGED")
    return tr("Your local settings changed. Review them before starting again.", "本机设置已更改，请核对后重新启动。");
  if (phase === "inspect" && /METADATA_UNAVAILABLE|INCOMPLETE_PLAN|PLAN_UNAVAILABLE|NETWORK_UNAVAILABLE|LOCAL_NOT_READY/.test(code))
    return tr("The estimate is incomplete. Start the service to check again.", "预估资料暂不完整，启动服务时会再次检查。");
  if (code === "DISTRIBUTION_REVOKED")
    return tr("This release has been withdrawn. Refresh the model list before starting.",
      "当前版本已撤销，请刷新模型列表后再启动。");
  if (code === "DEPLOYMENT_BUSY" || code === "INSTALLATION_BUSY")
    return tr("Another setup is still running. Wait for it to finish, then refresh.", "另一项准备工作仍在进行，请等待完成后刷新。");
  if (code === "DISK_UNAVAILABLE")
    return tr("Check that the model, app data and temporary folders are writable, then refresh.",
      "请确认模型、应用数据和临时目录所在的磁盘可读写，然后刷新。");
  if (code === "NETWORK_UNAVAILABLE")
    return tr("Check the connection and retry. Verified files will be reused.", "请检查网络后重试，已校验的文件会保留。");
  if (code === "PLAN_UNAVAILABLE" || code === "INCOMPLETE_PLAN")
    return tr("Startup checks could not finish. Check your connection and available memory, then retry.",
      "启动检查未完成，请检查网络和可用内存后重试。");
  if (code === "TRIAL_FAILED" || code === "PREVIOUS_FAILURE")
    return tr("The selected configuration failed a startup check. Refresh to look for a compatible alternative.",
      "所选方案未通过启动检查，请刷新以查找其他兼容方案。");
  if (code === "PROCESS_STOP_FAILED")
    return phase === "stop"
      ? tr("Stopping is taking longer than expected. IdleToken is retrying. Wait for the service to exit.",
        "服务停止时间较长，正在自动重试。请等待服务退出。")
      : tr("The service took longer than expected to stop. It has now exited. You can restart it.",
        "服务停止超时，现已退出。可以重新启动。");
  if (code === "INSTALLATION_INVALID" || code === "RUNTIME_MISMATCH")
    return tr("Local files do not match this setup. Refresh and retry to check and repair them.",
      "本机文件与所需配置不符，请刷新后重试以检查修复。");
  if (/DISTRIBUTION_EXPIRED/.test(code))
    return tr("Connect to refresh the model list before downloading.", "请联网更新模型列表后再下载。");
  if (/DISTRIBUTION_INVALID|DISTRIBUTION_STORAGE|DISTRIBUTION_UNAVAILABLE/.test(code))
    return tr("Unable to verify the model list. Check the connection and try again.", "无法验证模型列表，请检查网络后重试。");
  if (code === "MODEL_FOLDER_INVALID")
    return tr("Choose a model folder in Settings. Use a full path without parent directory references.",
      "请在设置中选择模型目录。使用完整路径，不能包含上级目录引用。");
  if (code === "REPLY_LIMIT_INVALID")
    return tr("In Settings, set the reply limit to a whole number from 0 to 2147483647.",
      "请在设置中将回复词元上限设为 0 到 2147483647 之间的整数。");
  if (code === "CREDENTIAL_INVALID")
    return tr("Correct the local API token in Settings. Use up to 4096 bytes without control characters.",
      "请在设置中修正本机 API 令牌，最多 4096 字节，不能包含控制字符。");
  if (code === "API_TOKEN_REQUIRED")
    return tr("This service requires a token. In Settings, enter the local API token again or turn off local authentication.",
      "本机服务需要 API 令牌。请在设置中重新输入令牌或关闭本机鉴权。");
  if (/LOCAL_NOT_READY|LOCAL_STATUS_INVALID/.test(code))
    return tr("The service could not be verified. Refresh and retry.", "服务未通过就绪检查，请刷新后重试。");
  if (/CAP_UNSUPPORTED|RESOURCE_LIMIT|LIMIT_UNSUPPORTED/.test(code))
    return tr("This setup can't enforce your limits. Check Resource limits under Customize. IdleToken won't relax them automatically.",
      "当前配置无法满足资源上限。请在「自定义配置」中检查「资源上限」。系统不会自动放宽限制。");
  if (/COMPONENT_PENDING/.test(code))
    return tr("Required files are not ready. Retry.", "运行组件尚未就绪，请重试。");
  if (/COMPONENT_REVIEW/.test(code))
    return tr("Requirements changed during setup. Retry to check the current options.",
      "准备期间运行条件已变化，请重试以重新匹配。");
  if (/COMPONENT_CHANGED|COMPONENT_HASH/.test(code))
    return tr("Required files changed or failed verification. Refresh and retry to repair them.",
      "运行组件已变化或校验失败，请刷新后重试以修复。");
  if (/COMPONENT_UNAVAILABLE/.test(code))
    return tr("Required files for this app release are unavailable. Retry later or check for an updated installer.",
      "此版本所需的运行组件暂不可用，请稍后重试或检查是否有新版安装包。");
  if (/COMPONENT_DOWNLOAD_FAILED/.test(code))
    return tr("Could not download required files. Check your connection and retry to resume.",
      "无法下载运行组件，请检查网络后重试，可从中断处继续。");
  if (/COMPONENT_DISK_SPACE/.test(code))
    return tr("Free space on the app data drive, then refresh.", "应用数据盘空间不足，请清理后刷新。");
  if (/COMPONENT_CACHE_UNSAFE/.test(code))
    return tr("Use an app data directory owned by you that other users cannot modify.",
      "应用数据目录须归当前用户所有，且不能允许其他用户写入。");
  if (/COMPONENT_CACHE_ERROR/.test(code))
    return tr("Cannot write the component cache. Check the app data directory and refresh.",
      "无法写入组件缓存，请检查应用数据目录后刷新。");
  if (/COMPONENT_BUSY/.test(code))
    return tr("Preparation is still in progress. Wait for it to finish and retry.", "正在准备组件，请稍后重试。");
  if (/COMPONENT_INDEX_INVALID|COMPONENT_MISSING|RUNTIME_MISSING|RUNTIME_UNAVAILABLE|MISSING_RUNTIME|RUNTIME_INVALID|EXECUTABLE_MISSING/.test(code))
    return tr("A required component is missing or damaged. Reinstall IdleToken and retry.", "缺少必需的运行组件或组件损坏，请重新安装 IdleToken 后重试。");
  if (/CONTEXT_|CTX_MISMATCH/.test(code))
    return tr("The selected context is unavailable. Choose another window or precision.", "当前配置无法使用所选上下文，请改选窗口或精度。");
  if (/RESOURCE_SNAPSHOT_CONFLICT/.test(code))
    return tr("Available memory changed during the check. Close other apps and refresh.", "评估时可用内存发生变化，请关闭其他应用后刷新。");
  if (/RESOURCE_INSUFFICIENT|OUT OF MEMORY|OUT_OF_MEMORY/.test(code))
    return tr("Insufficient memory. Free memory or check Resource limits, precision and context under Customize.",
      "可用内存不足。请释放内存，或在「自定义配置」中检查资源上限、精度和上下文。");
  if (/DISK_SPACE|NO SPACE LEFT|ENOSPC/.test(code))
    return tr("Free space for model files, app data or temporary files, then refresh.", "请清理模型、应用数据或临时文件所在磁盘的空间后刷新。");
  if (/PORT_|ADDRESS ALREADY IN USE/.test(code))
    return tr("The local port is unavailable. Change the local API port in Settings.", "本机端口不可用，请在设置中更改本机 API 端口。");
  if (/DEVICE_CHANGED/.test(code))
    return tr("The device changed. Refresh the hardware check before starting.", "设备已变化，请刷新检测后再启动。");
  if (/AMBIGUOUS_DEVICE/.test(code))
    return tr("Multiple devices match. IdleToken needs one identifiable device. Check your device settings and refresh.",
      "检测到多台可用设备，暂时无法确定使用哪一台。请检查系统设备设置后刷新。");
  if (/DRIVER_|_DRIVER/.test(code))
    return tr("Update the device driver and refresh.", "请更新设备驱动后刷新。");
  if (/UNSUPPORTED_DEVICE|NO_MATCHING_DEVICE/.test(code))
    return tr("No compatible model is available for this device yet. Check for driver updates and refresh.",
      "这台设备暂时没有可用的模型，请检查驱动更新后刷新。");
  if (/CAPABILITY_MISMATCH|FEATURE_UNAVAILABLE/.test(code))
    return tr("This setup lacks a feature you or a connected app requires. Check Customize or restore the previously working model.",
      "当前方案缺少你或已接入应用需要的功能。请检查自定义配置，或恢复之前可用的模型。");
  if (/CONFIG_UNSUPPORTED|FEATURE_UNSUPPORTED|NO_COMPATIBLE_PACKAGE/.test(code))
    return tr("No compatible setup found. Check the model, precision, context, required features and resource limits under Customize.",
      "暂无符合要求的方案。请在「自定义配置」中检查模型、精度、上下文、必要功能和资源上限。");
  if (/DEVICE_|UNSUPPORTED_|VARIANT_UNKNOWN/.test(code))
    return tr("This device cannot run the selected configuration. Try another precision or model.", "此设备不支持所选配置，请更换精度或模型。");
  if (/PLAN_MISMATCH|PACKAGE_MISMATCH|MODEL_MISMATCH/.test(code))
    return tr("The available package does not match your selection. Refresh or change the configuration.", "可用模型包与所选配置不符，请刷新或更换配置。");
  if (/METADATA_UNAVAILABLE/.test(code))
    return tr("Package information could not be verified. Check your connection and refresh.", "无法确认模型包信息，请检查网络连接后刷新。");
  if (/WEIGHTS_BAD_RANGE|WEIGHTS_NO_SOURCE|WEIGHTS_DOWNLOAD_INTERRUPTED|WEIGHTS_FAILED/.test(code))
    return tr("Download interrupted. Retry to resume from the last saved byte.",
      "下载中断，重试可从断点继续。");
  if (/WEIGHTS_FILE_CONFLICT/.test(code))
    return tr("An existing file belongs to a different revision. Move it or choose another model folder.",
      "已有同名文件与所选版本不符。请移走原文件或更换模型目录。");
  if (/HASH|SHA256|UNVERIFIED|INCOMPLETE|MISSING_COMPANION|MISSING_DRAFT|WEIGHTS_INVALID|WEIGHTS_REQUIRED|NOT_DOWNLOADED|ASSET_INVALID|NO_MODEL_ASSET/.test(code) && !/PLAN_|PREFLIGHT_/.test(code))
    return tr("Model files are incomplete or failed verification. Retry to repair them.", "模型文件缺失或未通过校验，请重试以修复。");
  if (/REPACK_REQUIRED/.test(code))
    return tr("This precision needs a conversion that is unavailable here. Select another precision.", "此精度需要本机尚不支持的格式转换，请改选精度。");
  if (/HYBRID|DRIVE|STREAM|OFFLOAD|NATIVE_RAM/.test(code))
    return tr("Some data may use system memory or disk. Speed and memory use are uncertain.", "混合模式可能使用系统内存或磁盘，速度及实际占用尚不确定。");
  if (/UNMEASURED|COARSE_FIT|PARTIAL_FIT|METAL_FIT|DEEPSEEK_FIT|QWEN_|NATIVE_/.test(code))
    return tr("Only a partial estimate is available. The full package will be checked before launch.", "目前只有部分资源预估，启动前会用完整模型包复核。");
  if (/FILES_CHANGED/.test(code))
    return tr("Model files changed. Refresh and retry.", "模型文件已变化，请刷新后重试。");
  if (/STORAGE_CHANGED/.test(code))
    return tr("The port or storage changed. Review the updated requirements.", "端口或磁盘状态已变化，请核对最新需求。");
  if (/SELECTION_CANCELLED/.test(code)) return tr("Cancelled.", "已取消。");
  if (/SELECTION_CHANGED/.test(code))
    return tr("Your selection changed. Start again with the new settings.", "配置已变化，请使用新配置重新启动。");
  switch (phase) {
    case "probe": return tr("Could not check this device. Retry the hardware check.", "无法读取本机设备信息，请重新检测。");
    case "blocked": return tr("This configuration is unavailable. Select a different precision or context.", "当前配置无法运行，请尝试其他精度或窗口。");
    case "start": return tr("The model failed to start. Refresh and check the model files and available memory.", "模型未能启动，请刷新并检查模型文件和可用内存。");
    case "download": return tr("Could not prepare the files. Check your connection and storage, then retry.", "文件准备失败，请检查网络和磁盘空间后重试。");
    case "cancel": return tr("Cancellation could not be verified. Retry cancelling.", "暂时无法确认是否取消，请重试取消操作。");
    case "stop": return tr("Could not stop the service. Retry stopping it.", "未能停止本机服务，请重试。");
    case "settings": return tr("Could not save these settings. Check your preferences and retry.", "未能保存设置，请检查配置后重试。");
    default: return tr("Resource requirements could not be fully checked. Refresh to try again.", "资源需求暂时无法完整评估，可刷新重试。");
  }
}

export function precisionOptions(profiles: readonly { quant: string }[], selected: string) {
  const choices = new Set(profiles.map(p => p.quant));
  return { choices: [...choices], unavailable: !!selected && !choices.has(selected) };
}
