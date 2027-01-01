static int api_token_ok(const idletoken_http_req *req, const char *api_token) {
    if (!api_token || !api_token[0]) return 1;   /* no token configured */
    char hv[IDLETOKEN_HTTP_HEADERS_CAP];
    if (idletoken_http_header_get(req, "authorization", hv, sizeof hv) == 0 &&
        idletoken_http_auth_value_matches(hv, api_token))
        return 1;
    if (idletoken_http_header_get(req, "x-api-key", hv, sizeof hv) == 0 &&
        strcmp(hv, api_token) == 0)
        return 1;
    return 0;
}
