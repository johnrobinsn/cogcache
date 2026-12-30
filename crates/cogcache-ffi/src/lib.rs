use cogcache_core::{
    CogCacheConfig, CogCacheStore, CogCacheToolKit, Embedder, IngestOptions, NoteOptions,
    OnnxEmbedderConfig, OnnxEmbeddingGemma2, SearchOptions, ToolKitConfig,
};
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

thread_local! {
    static LAST_ERR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

fn set_last_error(msg: impl ToString) {
    let s = msg.to_string().replace('\0', " ");
    LAST_ERR.with(|cell| {
        *cell.borrow_mut() = CString::new(s).ok();
    });
}

fn cstr_opt<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(p).to_str().ok() }
    }
}

fn into_c_string(s: String) -> *mut c_char {
    match CString::new(s.replace('\0', " ")) {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

pub struct CogCacheEmbedderHandle {
    embedder: Arc<dyn Embedder>,
}

pub struct CogCacheHandle {
    store: Arc<CogCacheStore>,
}

pub struct CogCacheToolKitHandle {
    toolkit: CogCacheToolKit,
}

#[no_mangle]
pub extern "C" fn cogcache_last_error() -> *const c_char {
    LAST_ERR.with(|cell| match &*cell.borrow() {
        Some(cs) => cs.as_ptr(),
        None => ptr::null(),
    })
}

#[no_mangle]
pub extern "C" fn cogcache_embedder_default() -> *mut CogCacheEmbedderHandle {
    clear_last_error();
    match OnnxEmbeddingGemma2::shared_default() {
        Ok(emb) => Box::into_raw(Box::new(CogCacheEmbedderHandle { embedder: emb })),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_embedder_open_onnx(
    hf_repo: *const c_char,
    local_dir: *const c_char,
    hf_token: *const c_char,
    intra_threads: i32,
) -> *mut CogCacheEmbedderHandle {
    clear_last_error();
    let mut cfg = OnnxEmbedderConfig::default();
    if let Some(r) = cstr_opt(hf_repo) {
        if !r.is_empty() {
            cfg.hf_repo = r.to_string();
        }
    }
    if let Some(d) = cstr_opt(local_dir) {
        if !d.is_empty() {
            cfg.local_dir = Some(PathBuf::from(d));
        }
    }
    if let Some(t) = cstr_opt(hf_token) {
        if !t.is_empty() {
            cfg.hf_token = Some(t.to_string());
        }
    }
    if intra_threads > 0 {
        cfg.intra_threads = intra_threads as usize;
    }
    match OnnxEmbeddingGemma2::load(cfg) {
        Ok(emb) => Box::into_raw(Box::new(CogCacheEmbedderHandle {
            embedder: Arc::new(emb),
        })),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_embedder_close(embedder: *mut CogCacheEmbedderHandle) {
    if !embedder.is_null() {
        unsafe {
            drop(Box::from_raw(embedder));
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_open(
    db_path: *const c_char,
    max_mb: f64,
    recency_weight: f64,
    enable_bg_eviction: bool,
    embedder: *const CogCacheEmbedderHandle,
) -> *mut CogCacheHandle {
    clear_last_error();
    let mut cfg = CogCacheConfig::default();
    cfg.max_mb = max_mb;
    cfg.recency_weight = recency_weight.max(0.0);
    cfg.enable_bg_eviction = enable_bg_eviction;
    let emb = if embedder.is_null() {
        None
    } else {
        Some(unsafe { Arc::clone(&(*embedder).embedder) })
    };
    let path_opt = cstr_opt(db_path).map(PathBuf::from);
    match CogCacheStore::open(path_opt.as_deref(), cfg, emb) {
        Ok(store) => Box::into_raw(Box::new(CogCacheHandle {
            store: Arc::new(store),
        })),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_close(cc: *mut CogCacheHandle) {
    if !cc.is_null() {
        unsafe {
            drop(Box::from_raw(cc));
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_ingest(
    cc: *mut CogCacheHandle,
    text: *const c_char,
    source: *const c_char,
    header: *const c_char,
    pinned: bool,
    embed: bool,
    thread_id: *const c_char,
) -> i32 {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    let text = cstr_opt(text).unwrap_or("");
    let source = cstr_opt(source).unwrap_or("stream");
    let header = cstr_opt(header).unwrap_or("");
    let thread_id = cstr_opt(thread_id).unwrap_or("");
    match store.ingest(
        text,
        IngestOptions {
            source,
            header,
            pinned,
            embed,
            thread_id,
        },
    ) {
        Ok(n) => n as i32,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_search_json(
    cc: *mut CogCacheHandle,
    query: *const c_char,
    top_k: i32,
    source_prefix: *const c_char,
    window: i32,
    max_chars: i32,
    recency_weight: f64,
    mode: *const c_char,
    best_last: bool,
    multihop: bool,
    snippet_chars: i32,
) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let query = cstr_opt(query).unwrap_or("");
    let source_prefix = cstr_opt(source_prefix).filter(|s| !s.is_empty());
    let mode = cstr_opt(mode).filter(|s| !s.is_empty()).unwrap_or("hybrid");
    let opts = SearchOptions {
        top_k: top_k.max(1) as usize,
        source_prefix,
        window: window.max(0) as usize,
        max_chars: if max_chars > 0 {
            Some(max_chars as usize)
        } else {
            None
        },
        recency_weight: if recency_weight >= 0.0 {
            Some(recency_weight)
        } else {
            None
        },
        mode,
        best_last,
        multihop,
        snippet_chars: if snippet_chars > 0 {
            snippet_chars as usize
        } else {
            280
        },
    };
    match store
        .search(query, opts)
        .and_then(|v| Ok(serde_json::to_string(&v)?))
    {
        Ok(js) => into_c_string(js),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_expand_json(
    cc: *mut CogCacheHandle,
    cid: i64,
    before: i32,
    after: i32,
    max_chars: i32,
) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let bef = before.max(0) as usize;
    let aft = after.max(0) as usize;
    let mc = if max_chars > 0 {
        max_chars as usize
    } else {
        6000
    };
    match store
        .expand(cid, bef, aft, mc)
        .and_then(|v| Ok(serde_json::to_string(&v)?))
    {
        Ok(js) => into_c_string(js),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_set_note(
    cc: *mut CogCacheHandle,
    key: *const c_char,
    title: *const c_char,
    body: *const c_char,
    constraints_json: *const c_char,
    priority: *const c_char,
    status: *const c_char,
    updated_seq: i64,
) -> i32 {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    let key = cstr_opt(key).unwrap_or("");
    let title = cstr_opt(title).unwrap_or("");
    let body = cstr_opt(body).unwrap_or("");
    let priority = cstr_opt(priority).unwrap_or("p1");
    let status = cstr_opt(status).unwrap_or("active");
    let constraints: Vec<String> = cstr_opt(constraints_json)
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();
    match store.set_note(
        key,
        title,
        body,
        NoteOptions {
            constraints: &constraints,
            priority,
            status,
            updated_seq,
        },
    ) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_get_note_json(
    cc: *mut CogCacheHandle,
    key: *const c_char,
) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let key = cstr_opt(key).unwrap_or("");
    match store.get_note(key) {
        Ok(Some(n)) => match serde_json::to_string(&n) {
            Ok(js) => into_c_string(js),
            Err(e) => {
                set_last_error(e);
                ptr::null_mut()
            }
        },
        Ok(None) => ptr::null_mut(),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_search_notes_json(
    cc: *mut CogCacheHandle,
    query: *const c_char,
    active_only: bool,
    limit: i32,
) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let query = cstr_opt(query).unwrap_or("");
    let lim = if limit > 0 {
        Some(limit as usize)
    } else {
        None
    };
    match store
        .search_notes(query, active_only, lim)
        .and_then(|v| Ok(serde_json::to_string(&v)?))
    {
        Ok(js) => into_c_string(js),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_set_note_status(
    cc: *mut CogCacheHandle,
    key: *const c_char,
    status: *const c_char,
) -> i32 {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    let key = cstr_opt(key).unwrap_or("");
    let status = cstr_opt(status).unwrap_or("active");
    match store.set_note_status(key, status) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_delete_note(cc: *mut CogCacheHandle, key: *const c_char) -> i32 {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    let key = cstr_opt(key).unwrap_or("");
    match store.delete_note(key) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_render_notes(
    cc: *mut CogCacheHandle,
    active_only: bool,
    max_items: i32,
) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let cap = if max_items > 0 {
        Some(max_items as usize)
    } else {
        None
    };
    match store.render_notes(active_only, cap) {
        Ok(s) => into_c_string(s),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_build_outline_note(
    cc: *mut CogCacheHandle,
    key: *const c_char,
    title: *const c_char,
    max_entries: i32,
) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let key = cstr_opt(key).unwrap_or("outline");
    let title = cstr_opt(title).unwrap_or("Memory Outline");
    let me = max_entries.max(1) as usize;
    match store.build_outline_note(key, title, me) {
        Ok(s) => into_c_string(s),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_evict(cc: *mut CogCacheHandle, batch_rows: i32) -> i32 {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    match store.evict_if_needed(batch_rows.max(1) as usize) {
        Ok(n) => n as i32,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_checkpoint_wal(cc: *mut CogCacheHandle) -> i32 {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    match store.checkpoint_wal() {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_stats_json(cc: *mut CogCacheHandle) -> *mut c_char {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    match store.stats().and_then(|s| Ok(serde_json::to_string(&s)?)) {
        Ok(js) => into_c_string(js),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_serialize(
    cc: *mut CogCacheHandle,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    clear_last_error();
    if cc.is_null() || out_buf.is_null() || out_len.is_null() {
        set_last_error("null pointer passed to cogcache_serialize");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    match store.snapshot() {
        Ok(mut vec) => {
            vec.shrink_to_fit();
            let ptr = vec.as_mut_ptr();
            let len = vec.len();
            std::mem::forget(vec);
            unsafe {
                *out_buf = ptr;
                *out_len = len;
            }
            0
        }
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_deserialize(
    buf: *const u8,
    len: usize,
    max_mb: f64,
    recency_weight: f64,
    embedder: *const CogCacheEmbedderHandle,
) -> *mut CogCacheHandle {
    clear_last_error();
    if buf.is_null() || len == 0 {
        set_last_error("empty buffer passed to cogcache_deserialize");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(buf, len) };
    let mut cfg = CogCacheConfig::default();
    cfg.max_mb = max_mb;
    cfg.recency_weight = recency_weight.max(0.0);
    let emb = if embedder.is_null() {
        None
    } else {
        Some(unsafe { Arc::clone(&(*embedder).embedder) })
    };
    match CogCacheStore::from_snapshot(slice, cfg, emb) {
        Ok(store) => Box::into_raw(Box::new(CogCacheHandle {
            store: Arc::new(store),
        })),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_new(
    cc: *const CogCacheHandle,
    include_notes: bool,
    auto_expand_top: i32,
    max_tool_chars: i32,
) -> *mut CogCacheToolKitHandle {
    cogcache_toolkit_new_with_prefix(cc, include_notes, auto_expand_top, max_tool_chars, ptr::null())
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_new_with_prefix(
    cc: *const CogCacheHandle,
    include_notes: bool,
    auto_expand_top: i32,
    max_tool_chars: i32,
    tool_prefix: *const c_char,
) -> *mut CogCacheToolKitHandle {
    clear_last_error();
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { Arc::clone(&(*cc).store) };
    let mut cfg = ToolKitConfig::default();
    cfg.include_notes = include_notes;
    cfg.auto_expand_top = auto_expand_top.max(0) as usize;
    if max_tool_chars > 0 {
        cfg.max_tool_chars = max_tool_chars as usize;
    }
    if let Some(p) = cstr_opt(tool_prefix) {
        cfg.tool_prefix = p.to_string();
    }
    Box::into_raw(Box::new(CogCacheToolKitHandle {
        toolkit: CogCacheToolKit::new(store, cfg),
    }))
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_close(tk: *mut CogCacheToolKitHandle) {
    if !tk.is_null() {
        unsafe {
            drop(Box::from_raw(tk));
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_handles_tool(
    tk: *const CogCacheToolKitHandle,
    tool_name: *const c_char,
) -> bool {
    if tk.is_null() {
        return false;
    }
    let Some(name) = cstr_opt(tool_name) else {
        return false;
    };
    unsafe { (*tk).toolkit.handles_tool(name) }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_schemas_json(
    tk: *const CogCacheToolKitHandle,
    format: *const c_char,
) -> *mut c_char {
    clear_last_error();
    if tk.is_null() {
        set_last_error("null CogCacheToolKitHandle");
        return ptr::null_mut();
    }
    let toolkit = unsafe { &(*tk).toolkit };
    let fmt = cstr_opt(format).unwrap_or("openai");
    match toolkit.schemas_json(fmt) {
        Ok(js) => into_c_string(js),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_system_prompt(
    tk: *const CogCacheToolKitHandle,
    include_notes: bool,
    include_outline: bool,
    outline_key: *const c_char,
) -> *mut c_char {
    clear_last_error();
    if tk.is_null() {
        set_last_error("null CogCacheToolKitHandle");
        return ptr::null_mut();
    }
    let toolkit = unsafe { &(*tk).toolkit };
    let okey = cstr_opt(outline_key).filter(|s| !s.is_empty());
    match toolkit.system_prompt(include_notes, include_outline, okey) {
        Ok(s) => into_c_string(s),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_call(
    tk: *mut CogCacheToolKitHandle,
    tool_name: *const c_char,
    args_json: *const c_char,
) -> *mut c_char {
    clear_last_error();
    if tk.is_null() {
        set_last_error("null CogCacheToolKitHandle");
        return ptr::null_mut();
    }
    let toolkit = unsafe { &(*tk).toolkit };
    let name = cstr_opt(tool_name).unwrap_or("");
    let args = cstr_opt(args_json).unwrap_or("{}");
    match toolkit.call(name, args) {
        Ok(out) => into_c_string(out),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_next_turn(tk: *mut CogCacheToolKitHandle) -> i64 {
    clear_last_error();
    if tk.is_null() {
        set_last_error("null CogCacheToolKitHandle");
        return -1;
    }
    unsafe { (*tk).toolkit.next_turn() }
}

#[no_mangle]
pub extern "C" fn cogcache_toolkit_reset_seen(tk: *mut CogCacheToolKitHandle) {
    if !tk.is_null() {
        unsafe { (*tk).toolkit.reset_seen() };
    }
}

#[no_mangle]
pub extern "C" fn cogcache_free_string(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_free_bytes(buf: *mut u8, len: usize) {
    if !buf.is_null() && len > 0 {
        unsafe {
            drop(Vec::from_raw_parts(buf, len, len));
        }
    }
}
