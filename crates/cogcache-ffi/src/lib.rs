use cogcache_core::{
    CogCacheConfig, CogCacheStore, Embedder, OnnxEmbedderConfig, OnnxEmbeddingGemma2,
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
    store: CogCacheStore,
}

#[no_mangle]
pub extern "C" fn cogcache_last_error() -> *const c_char {
    LAST_ERR.with(|cell| match &*cell.borrow() {
        Some(cs) => cs.as_ptr(),
        None => ptr::null(),
    })
}

#[no_mangle]
pub extern "C" fn cogcache_embedder_open_onnx(
    hf_repo: *const c_char,
    local_dir: *const c_char,
    hf_token: *const c_char,
    intra_threads: i32,
) -> *mut CogCacheEmbedderHandle {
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
    l3_max_mb: f64,
    enable_bg_eviction: bool,
    embedder: *const CogCacheEmbedderHandle,
) -> *mut CogCacheHandle {
    let mut cfg = CogCacheConfig::default();
    cfg.l3_max_mb = l3_max_mb;
    cfg.enable_bg_eviction = enable_bg_eviction;
    let emb = if embedder.is_null() {
        None
    } else {
        Some(unsafe { Arc::clone(&(*embedder).embedder) })
    };
    let path_opt = cstr_opt(db_path).map(PathBuf::from);
    match CogCacheStore::open(path_opt.as_deref(), cfg, emb) {
        Ok(store) => Box::into_raw(Box::new(CogCacheHandle { store })),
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
pub extern "C" fn cogcache_upsert_l2(
    cc: *mut CogCacheHandle,
    slug: *const c_char,
    title: *const c_char,
    body: *const c_char,
    status: *const c_char,
    priority: *const c_char,
    constraints_json: *const c_char,
    updated_seq: i64,
) -> i32 {
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    let slug = cstr_opt(slug).unwrap_or("");
    let title = cstr_opt(title).unwrap_or("");
    let body = cstr_opt(body).unwrap_or("");
    let status = cstr_opt(status).unwrap_or("active");
    let priority = cstr_opt(priority).unwrap_or("p1");
    let constraints: Vec<String> = cstr_opt(constraints_json)
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();
    match store.upsert_l2_thread(slug, title, body, status, priority, &constraints, updated_seq) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_ingest_l3_text(
    cc: *mut CogCacheHandle,
    text: *const c_char,
    ref_name: *const c_char,
    thread_id: *const c_char,
    header: *const c_char,
    pinned: bool,
    embed_dense: bool,
) -> i32 {
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    let text = cstr_opt(text).unwrap_or("");
    let ref_name = cstr_opt(ref_name).unwrap_or("stream");
    let thread_id = cstr_opt(thread_id).unwrap_or("");
    let header = cstr_opt(header).unwrap_or("");
    match store.ingest_l3_text(text, ref_name, thread_id, header, pinned, embed_dense) {
        Ok(n) => n as i32,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_l3_search_json(
    cc: *mut CogCacheHandle,
    query: *const c_char,
    top_k: i32,
    mode: *const c_char,
    snippet_chars: i32,
) -> *mut c_char {
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let query = cstr_opt(query).unwrap_or("");
    let mode = cstr_opt(mode).unwrap_or("hybrid");
    let k = top_k.max(1) as usize;
    let snip = if snippet_chars > 0 { snippet_chars as usize } else { 280 };
    match store.l3_search(query, k, mode, snip).and_then(|v| Ok(serde_json::to_string(&v)?)) {
        Ok(js) => into_c_string(js),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_l3_read_neighbors_json(
    cc: *mut CogCacheHandle,
    cid: i64,
    before: i32,
    after: i32,
    max_chars: i32,
) -> *mut c_char {
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let bef = before.max(0) as usize;
    let aft = after.max(0) as usize;
    let mc = if max_chars > 0 { max_chars as usize } else { 6000 };
    match store
        .l3_read_neighbors(cid, bef, aft, mc)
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
pub extern "C" fn cogcache_build_l2_outline(
    cc: *mut CogCacheHandle,
    slug: *const c_char,
    title: *const c_char,
    max_entries: i32,
) -> *mut c_char {
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return ptr::null_mut();
    }
    let store = unsafe { &(*cc).store };
    let slug = cstr_opt(slug).unwrap_or("l2-map");
    let title = cstr_opt(title).unwrap_or("L3 Memory Map");
    let me = max_entries.max(1) as usize;
    match store.build_l2_outline(slug, title, me) {
        Ok(s) => into_c_string(s),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_evict_fifo(cc: *mut CogCacheHandle, batch_rows: i32) -> i32 {
    if cc.is_null() {
        set_last_error("null CogCacheHandle");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    match store.evict_fifo_if_needed(batch_rows.max(1) as usize) {
        Ok(n) => n as i32,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn cogcache_stats_json(cc: *mut CogCacheHandle) -> *mut c_char {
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
    if cc.is_null() || out_buf.is_null() || out_len.is_null() {
        set_last_error("null pointer passed to cogcache_serialize");
        return -1;
    }
    let store = unsafe { &(*cc).store };
    match store.snapshot_bytes() {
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
    l3_max_mb: f64,
    embedder: *const CogCacheEmbedderHandle,
) -> *mut CogCacheHandle {
    if buf.is_null() || len == 0 {
        set_last_error("empty buffer passed to cogcache_deserialize");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(buf, len) };
    let mut cfg = CogCacheConfig::default();
    cfg.l3_max_mb = l3_max_mb;
    let emb = if embedder.is_null() {
        None
    } else {
        Some(unsafe { Arc::clone(&(*embedder).embedder) })
    };
    match CogCacheStore::from_snapshot(slice, cfg, emb) {
        Ok(store) => Box::into_raw(Box::new(CogCacheHandle { store })),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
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
