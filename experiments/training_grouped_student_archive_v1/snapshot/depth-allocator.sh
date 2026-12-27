# Keep execution pinned, change memory allocation in the child CPU process only.
export LD_PRELOAD=/lib64/libjemalloc.so.2
export MALLOC_CONF='narenas:1,oversize_threshold:0,dirty_decay_ms:5000,muzzy_decay_ms:15000,background_thread:false'
