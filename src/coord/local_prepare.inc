    size_t uplen = 0;
    char *up;
    if (is_anthropic) {
        up = llama_anthropic_upstream_body(req, want_stream, &uplen);
    } else {

        size_t dlen = 0;
        char *demoted = idletoken_openai_demote_system((const char *)req->body,
                                                       req->body_len, &dlen);
        if (demoted)
            fprintf(stderr, "coord: chat: demoted non-leading system/developer "
                            "role(s) to user (OpenAI face)\n");
        up = llama_openai_upstream_body(demoted ? demoted
                                                : (const char *)req->body,
                                        demoted ? dlen : req->body_len,
                                        want_stream,
                                        0, &uplen);
        free(demoted);
    }
    if (!up) {
        idletoken_http_send_error(conn_fd, 400,
                                  is_anthropic ? "missing or empty 'messages'/'content'"
                                               : "missing or malformed JSON body");
        return;
    }
    if (job->record.app >= ACT_CLAUDE)
        job->dependencies = act_dependencies(up, uplen);
