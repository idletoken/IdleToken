import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { AttachmentError, fileError, MAX_FILES, readAttachment, TEXT_BUDGET, type PendingFile } from "./chatFiles";

function draft() {
  return { files: [] as PendingFile[], queue: Promise.resolve(), jobs: 0 };
}

// Reads may finish after a thread switch, a reset or a second paste. Keep
// ownership, ordering and the remaining budget on the same draft object.
export function useChatFiles(thread: string | null, model: string, vision: boolean, zh: boolean) {
  const current = useRef(draft());
  const [pending, setPending] = useState<PendingFile[]>([]);
  const [reading, setReading] = useState(false);
  const [attachError, setAttachError] = useState("");

  function clearFiles() {
    current.current = draft();
    setPending([]);
    setReading(false);
    setAttachError("");
  }
  useLayoutEffect(() => {
    clearFiles();
    return () => { current.current = draft(); };
  }, [thread, model, vision]);

  function removeFile(index: number) {
    const owner = current.current;
    owner.files = owner.files.filter((_, i) => i !== index);
    setPending(owner.files);
    setAttachError("");
  }

  const addFiles = useCallback((files: File[]) => {
    if (!files.length) return;
    const owner = current.current;
    owner.jobs++;
    setReading(true);
    setAttachError("");
    owner.queue = owner.queue.then(async () => {
      const failed: string[] = [];
      for (const file of files) {
        if (owner !== current.current) return;
        if (owner.files.length >= MAX_FILES) {
          failed.push(fileError(new AttachmentError("count"), zh));
          break;
        }
        const remaining = owner.files.reduce((n, f) => f.kind === "document" ? n - f.bytes : n, TEXT_BUDGET);
        try {
          const fileData = await readAttachment(file, vision, remaining);
          if (owner !== current.current) return;
          owner.files = [...owner.files, fileData];
          setPending(owner.files);
        } catch (e) {
          failed.push(file.name + " · " + fileError(e, zh));
          if (failed.length === MAX_FILES) break;
        }
      }
      if (owner !== current.current) return;
      if (failed.length) setAttachError(failed.join(" · "));
      if (--owner.jobs === 0) setReading(false);
    });
  }, [vision, zh]);

  return { pending, reading, isReading: () => current.current.jobs > 0, attachError, addFiles, removeFile, clearFiles };
}
