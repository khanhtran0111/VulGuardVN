# Manual review of 50 pairs near τ = 0.85 (|tok_sim − τ| ≤ 0.03)

Mark each pair: [ ] same function (before/after a fix, renamed)  [ ] different functions.

## devign_00482 (y=1) vs devign_09138 (y=1): tok_sim=0.820, cos=0.886

```diff
--- devign_00482
+++ devign_09138
@@ -1,3 +1,3 @@
-static void gen_tlbre_440(DisasContext *ctx)
+static void gen_tlbre_40x(DisasContext *ctx)
 
 {
@@ -21,19 +21,15 @@
     case 0:
 
+        gen_helper_4xx_tlbre_hi(cpu_gpr[rD(ctx->opcode)], cpu_env,
+
+                                cpu_gpr[rA(ctx->opcode)]);
+
+        break;
+
     case 1:
 
-    case 2:
+        gen_helper_4xx_tlbre_lo(cpu_gpr[rD(ctx->opcode)], cpu_env,
 
-        {
-
-            TCGv_i32 t0 = tcg_const_i32(rB(ctx->opcode));
-
-            gen_helper_440_tlbre(cpu_gpr[rD(ctx->opcode)], cpu_env,
-
-                                 t0, cpu_gpr[rA(ctx->opcode)]);
-
-            tcg_temp_free_i32(t0);
-
-        }
+                                cpu_gpr[rA(ctx->opcode)]);
 
         break;
```

- [ ] same function  - [ ] different functions

## devign_16825 (y=0) vs devign_26431 (y=0): tok_sim=0.821, cos=0.827

```diff
--- devign_16825
+++ devign_26431
@@ -1,3 +1,3 @@
-static inline void downmix_3f_to_stereo(float *samples)
+static inline void downmix_3f_1r_to_dolby(float *samples)
 
 {
@@ -7,9 +7,9 @@
     for (i = 0; i < 256; i++) {
 
-        samples[i] += samples[i + 256];
+        samples[i] += (samples[i + 256] - samples[i + 768]);
 
-        samples[i + 256] = samples[i + 512];
+        samples[i + 256] += (samples[i + 512] + samples[i + 768]);
 
-        samples[i + 512] = 0;
+        samples[i + 512] = samples[i + 768] = 0;
 
     }
```

- [ ] same function  - [ ] different functions

## devign_17859 (y=1) vs devign_20340 (y=1): tok_sim=0.822, cos=0.687

```diff
--- devign_17859
+++ devign_20340
@@ -1,3 +1,3 @@
-static void pc87312_class_init(ObjectClass *klass, void *data)
+static void i8042_class_initfn(ObjectClass *klass, void *data)
 
 {
@@ -5,11 +5,9 @@
     DeviceClass *dc = DEVICE_CLASS(klass);
 
-    dc->realize = pc87312_realize;
+    dc->realize = i8042_realizefn;
 
-    dc->reset = pc87312_reset;
+    dc->no_user = 1;
 
-    dc->vmsd = &vmstate_pc87312;
-
-    dc->props = pc87312_properties;
+    dc->vmsd = &vmstate_kbd_isa;
 
 }
```

- [ ] same function  - [ ] different functions

## devign_09338 (y=1) vs devign_17859 (y=1): tok_sim=0.822, cos=0.673

```diff
--- devign_09338
+++ devign_17859
@@ -1,3 +1,3 @@
-static void pit_common_class_init(ObjectClass *klass, void *data)
+static void pc87312_class_init(ObjectClass *klass, void *data)
 
 {
@@ -5,9 +5,11 @@
     DeviceClass *dc = DEVICE_CLASS(klass);
 
-    dc->realize = pit_common_realize;
+    dc->realize = pc87312_realize;
 
-    dc->vmsd = &vmstate_pit_common;
+    dc->reset = pc87312_reset;
 
-    dc->no_user = 1;
+    dc->vmsd = &vmstate_pc87312;
+
+    dc->props = pc87312_properties;
 
 }
```

- [ ] same function  - [ ] different functions

## devign_07347 (y=1) vs devign_13260 (y=1): tok_sim=0.822, cos=0.853

```diff
--- devign_07347
+++ devign_13260
@@ -1,43 +1,77 @@
-static int bochs_open(BlockDriverState *bs, QDict *options, int flags,
-                      Error **errp)
+static int bochs_open(BlockDriverState *bs, int flags)
+
 {
+
     BDRVBochsState *s = bs->opaque;
-    uint32_t i;
+
+    int i;
+
     struct bochs_header bochs;
-    int ret;
+
+    struct bochs_header_v1 header_v1;
+
     bs->read_only = 1; // no write support yet
-    ret = bdrv_pread(bs->file, 0, &bochs, sizeof(bochs));
-    if (ret < 0) {
-        return ret;
+
+    if (bdrv_pread(bs->file, 0, &bochs, sizeof(bochs)) != sizeof(bochs)) {
+
+        goto fail;
+
+    }
+
     if (strcmp(bochs.magic, HEADER_MAGIC) ||
+
         strcmp(bochs.type, REDOLOG_TYPE) ||
+
         strcmp(bochs.subtype, GROWING_TYPE) ||
+
     ((le32_to_cpu(bochs.version) != HEADER_VERSION) &&
+
     (le32_to_cpu(bochs.version) != HEADER_V1))) {
-        error_setg(errp, "Image not in Bochs format");
-        return -EINVAL;
+
+        return -EMEDIUMTYPE;
+
+    }
+
     if (le32_to_cpu(bochs.version) == HEADER_V1) {
-        bs->total_sectors = le64_to_cpu(bochs.extra.redolog_v1.disk) / 512;
+
+      memcpy(&header_v1, &bochs, sizeof(bochs));
+
+      bs->total_sectors = le64_to_cpu(header_v1.extra.redolog.disk) / 512;
+
     } else {
-        bs->total_sectors = le64_to_cpu(bochs.extra.redolog.disk) / 512;
-    s->catalog_size = le32_to_cpu(bochs.catalog);
+
+      bs->total_sectors = le64_to_cpu(bochs.extra.redolog.disk) / 512;
+
+    }
+
+    s->catalog_size = le32_to_cpu(bochs.extra.redolog.catalog);
+
     s->catalog_bitmap = g_malloc(s->catalog_size * 4);
-    ret = bdrv_pread(bs->file, le32_to_cpu(bochs.header), s->catalog_bitmap,
-                     s->catalog_size * 4);
-    if (ret < 0) {
-        goto fail;
+
+    if (bdrv_pread(bs->file, le32_to_cpu(bochs.header), s->catalog_bitmap,
+
+                   s->catalog_size * 4) != s->catalog_size * 4)
+
+    goto fail;
+
     for (i = 0; i < s->catalog_size; i++)
+
     le32_to_cpus(&s->catalog_bitmap[i]);
+
     s->data_offset = le32_to_cpu(bochs.header) + (s->catalog_size * 4);
```

- [ ] same function  - [ ] different functions

## devign_04949 (y=0) vs devign_24692 (y=0): tok_sim=0.824, cos=0.772

```diff
--- devign_04949
+++ devign_24692
@@ -1,11 +1,9 @@
-static void omap_mpui_io_write(void *opaque, target_phys_addr_t addr,
+static void error_mem_write(void *opaque, target_phys_addr_t addr,
 
-                               uint64_t value, unsigned size)
+                            uint64_t value, unsigned size)
 
 {
 
-    /* FIXME: infinite loop */
-
-    omap_badwidth_write16(opaque, addr, value);
+    abort();
 
 }
```

- [ ] same function  - [ ] different functions

## devign_08931 (y=0) vs devign_21372 (y=1): tok_sim=0.825, cos=0.976

```diff
--- devign_08931
+++ devign_21372
@@ -1,69 +1,71 @@
 setup_sigcontext(struct target_sigcontext *sc, struct target_fpstate *fpstate,
 
-         CPUX86State *env, abi_ulong mask, abi_ulong fpstate_addr)
+         CPUX86State *env, unsigned long mask)
 
 {
 
-    CPUState *cs = CPU(x86_env_get_cpu(env));
-
     int err = 0;
 
-    uint16_t magic;
+    err |= __put_user(env->segs[R_GS], (unsigned int *)&sc->gs);
 
-    /* already locked in setup_frame() */
+    err |= __put_user(env->segs[R_FS], (unsigned int *)&sc->fs);
 
-    __put_user(env->segs[R_GS].selector, (unsigned int *)&sc->gs);
+    err |= __put_user(env->segs[R_ES], (unsigned int *)&sc->es);
 
-    __put_user(env->segs[R_FS].selector, (unsigned int *)&sc->fs);
+    err |= __put_user(env->segs[R_DS], (unsigned int *)&sc->ds);
 
-    __put_user(env->segs[R_ES].selector, (unsigned int *)&sc->es);
+    err |= __put_user(env->regs[R_EDI], &sc->edi);
 
-    __put_user(env->segs[R_DS].selector, (unsigned int *)&sc->ds);
+    err |= __put_user(env->regs[R_ESI], &sc->esi);
 
-    __put_user(env->regs[R_EDI], &sc->edi);
+    err |= __put_user(env->regs[R_EBP], &sc->ebp);
 
-    __put_user(env->regs[R_ESI], &sc->esi);
+    err |= __put_user(env->regs[R_ESP], &sc->esp);
 
-    __put_user(env->regs[R_EBP], &sc->ebp);
+    err |= __put_user(env->regs[R_EBX], &sc->ebx);
 
-    __put_user(env->regs[R_ESP], &sc->esp);
+    err |= __put_user(env->regs[R_EDX], &sc->edx);
 
-    __put_user(env->regs[R_EBX], &sc->ebx);
+    err |= __put_user(env->regs[R_ECX], &sc->ecx);
 
-    __put_user(env->regs[R_EDX], &sc->edx);
+    err |= __put_user(env->regs[R_EAX], &sc->eax);
 
-    __put_user(env->regs[R_ECX], &sc->ecx);
+    err |= __put_user(env->exception_index, &sc->trapno);
 
-    __put_user(env->regs[R_EAX], &sc->eax);
+    err |= __put_user(env->error_code, &sc->err);
 
-    __put_user(cs->exception_index, &sc->trapno);
+    err |= __put_user(env->eip, &sc->eip);
 
-    __put_user(env->error_code, &sc->err);
+    err |= __put_user(env->segs[R_CS], (unsigned int *)&sc->cs);
 
-    __put_user(env->eip, &sc->eip);
+    err |= __put_user(env->eflags, &sc->eflags);
 
-    __put_user(env->segs[R_CS].selector, (unsigned int *)&sc->cs);
+    err |= __put_user(env->regs[R_ESP], &sc->esp_at_signal);
 
-    __put_user(env->eflags, &sc->eflags);
+    err |= __put_user(env->segs[R_SS], (unsigned int *)&sc->ss);
 
-    __put_user(env->regs[R_ESP], &sc->esp_at_signal);
+#if 0
 
-    __put_user(env->segs[R_SS].selector, (unsigned int *)&sc->ss);
+    tmp = save_i387(fpstate);
 
-        cpu_x86_fsave(env, fpstate_addr, 1);
+    if (tmp < 0)
 
```

- [ ] same function  - [ ] different functions

## devign_18156 (y=0) vs devign_18256 (y=0): tok_sim=0.825, cos=0.614

```diff
--- devign_18156
+++ devign_18256
@@ -1,3 +1,3 @@
-static void spr_write_ibatl_h (void *opaque, int sprn)
+static void spr_write_40x_sler (void *opaque, int sprn)
 
 {
@@ -5,5 +5,11 @@
     DisasContext *ctx = opaque;
 
-    gen_op_store_ibatl((sprn - SPR_IBAT4L) / 2);
+    gen_op_store_40x_sler();
+
+    /* We must stop the translation as we may have changed
+
+     * some regions endianness
+
+     */
 
     RET_STOP(ctx);
```

- [ ] same function  - [ ] different functions

## devign_06306 (y=0) vs devign_22424 (y=0): tok_sim=0.827, cos=0.954

```diff
--- devign_06306
+++ devign_22424
@@ -1,3 +1,5 @@
-static int mpegts_read_header(AVFormatContext *s)
+static int mpegts_read_header(AVFormatContext *s,
+
+                              AVFormatParameters *ap)
 
 {
@@ -5,27 +7,33 @@
     MpegTSContext *ts = s->priv_data;
 
-    AVIOContext *pb   = s->pb;
+    AVIOContext *pb = s->pb;
 
-    uint8_t buf[8 * 1024] = {0};
+    uint8_t buf[5*1024];
 
     int len;
 
-    int64_t pos, probesize =
+    int64_t pos;
 
-#if AV_HAVE_INCOMPATIBLE_LIBAV_ABI
+#if FF_API_FORMAT_PARAMETERS
 
-                             s->probesize ? s->probesize : s->probesize2;
+    if (ap) {
 
-#else
+        if (ap->mpeg2ts_compute_pcr)
 
-                             s->probesize;
+            ts->mpeg2ts_compute_pcr = ap->mpeg2ts_compute_pcr;
+
+        if(ap->mpeg2ts_raw){
+
+            av_log(s, AV_LOG_ERROR, "use mpegtsraw_demuxer!\n");
+
+            return -1;
+
+        }
+
+    }
 
 #endif
 
-    if (ffio_ensure_seekback(pb, probesize) < 0)
-
-        av_log(s, AV_LOG_WARNING, "Failed to allocate buffers for seekback\n");
-
-    /* read the first 8192 bytes to get packet size */
+    /* read the first 1024 bytes to get packet size */
 
     pos = avio_tell(pb);
@@ -33,15 +41,15 @@
     len = avio_read(pb, buf, sizeof(buf));
 
-    ts->raw_packet_size = get_packet_size(buf, len);
+    if (len != sizeof(buf))
 
-    if (ts->raw_packet_size <= 0) {
+        goto fail;
 
-        av_log(s, AV_LOG_WARNING, "Could not detect TS packet size, defaulting to non-FEC/DVHS\n");
+    ts->raw_packet_size = get_packet_size(buf, sizeof(buf));
 
-        ts->raw_packet_size = TS_PACKET_SIZE;
+    if (ts->raw_packet_size <= 0)
 
-    }
+        goto fail;
 
-    ts->stream     = s;
+    ts->stream = s;
 
     ts->auto_guess = 0;
@@ -51,7 +59,9 @@
         /* normal demux */
 
```

- [ ] same function  - [ ] different functions

## devign_04940 (y=0) vs devign_18159 (y=0): tok_sim=0.829, cos=0.874

```diff
--- devign_04940
+++ devign_18159
@@ -1,11 +1,11 @@
-static void mmio_ide_cmd_write(void *opaque, target_phys_addr_t addr,
+static uint64_t mmio_ide_status_read(void *opaque, target_phys_addr_t addr,
 
-                               uint64_t val, unsigned size)
+                                     unsigned size)
 
 {
 
-    MMIOState *s = opaque;
+    MMIOState *s= opaque;
 
-    ide_cmd_write(&s->bus, 0, val);
+    return ide_status_read(&s->bus, 0);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_04792 (y=1) vs devign_14816 (y=1): tok_sim=0.829, cos=0.877

```diff
--- devign_04792
+++ devign_14816
@@ -1,3 +1,3 @@
-uint64_t HELPER(get_cp_reg64)(CPUARMState *env, void *rip)
+void HELPER(set_cp_reg64)(CPUARMState *env, void *rip, uint64_t value)
 
 {
@@ -5,5 +5,5 @@
     const ARMCPRegInfo *ri = rip;
 
-    return ri->readfn(env, ri);
+    ri->writefn(env, ri, value);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_01538 (y=0) vs devign_04261 (y=0): tok_sim=0.829, cos=0.934

```diff
--- devign_01538
+++ devign_04261
@@ -1,9 +1,9 @@
-void ff_put_h264_qpel8_mc20_msa(uint8_t *dst, const uint8_t *src,
+void ff_put_h264_qpel16_mc22_msa(uint8_t *dst, const uint8_t *src,
 
-                                ptrdiff_t stride)
+                                 ptrdiff_t stride)
 
 {
 
-    avc_luma_hz_8w_msa(src - 2, stride, dst, stride, 8);
+    avc_luma_mid_16w_msa(src - (2 * stride) - 2, stride, dst, stride, 16);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_07725 (y=0) vs devign_11643 (y=0): tok_sim=0.829, cos=0.939

```diff
--- devign_07725
+++ devign_11643
@@ -1,9 +1,9 @@
-void ff_put_h264_qpel16_mc01_msa(uint8_t *dst, const uint8_t *src,
+void ff_put_h264_qpel4_mc20_msa(uint8_t *dst, const uint8_t *src,
 
-                                 ptrdiff_t stride)
+                                ptrdiff_t stride)
 
 {
 
-    avc_luma_vt_qrt_16w_msa(src - (stride * 2), stride, dst, stride, 16, 0);
+    avc_luma_hz_4w_msa(src - 2, stride, dst, stride, 4);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_05210 (y=0) vs devign_05648 (y=0): tok_sim=0.832, cos=0.730

```diff
--- devign_05210
+++ devign_05648
@@ -1,3 +1,3 @@
-static void qmp_input_type_null(Visitor *v, const char *name, Error **errp)
+static void qmp_input_start_list(Visitor *v, const char *name, Error **errp)
 
 {
@@ -5,7 +5,11 @@
     QmpInputVisitor *qiv = to_qiv(v);
 
-    QObject *qobj = qmp_input_get_object(qiv, name, true, errp);
+    QObject *qobj = qmp_input_get_object(qiv, name, true);
 
-    if (!qobj) {
+    if (!qobj || qobject_type(qobj) != QTYPE_QLIST) {
+
+        error_setg(errp, QERR_INVALID_PARAMETER_TYPE, name ? name : "null",
+
+                   "list");
 
         return;
@@ -13,11 +17,5 @@
     }
 
-    if (qobject_type(qobj) != QTYPE_QNULL) {
-
-        error_setg(errp, QERR_INVALID_PARAMETER_TYPE, name ? name : "null",
-
-                   "null");
-
-    }
+    qmp_input_push(qiv, qobj, errp);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_01542 (y=0) vs devign_03125 (y=0): tok_sim=0.835, cos=0.849

```diff
--- devign_01542
+++ devign_03125
@@ -1,3 +1,3 @@
-static inline void mix_dualmono_to_mono(AC3DecodeContext *ctx)
+static inline void mix_2f_1r_to_mono(AC3DecodeContext *ctx)
 
 {
@@ -9,7 +9,9 @@
     for (i = 0; i < 256; i++)
 
-        output[1][i] += output[2][i];
+        output[1][i] += (output[2][i] + output[3][i]);
 
     memset(output[2], 0, sizeof(output[2]));
 
+    memset(output[3], 0, sizeof(output[3]));
+
 }
```

- [ ] same function  - [ ] different functions

## devign_13509 (y=0) vs devign_26480 (y=0): tok_sim=0.836, cos=0.836

```diff
--- devign_13509
+++ devign_26480
@@ -1,9 +1,9 @@
-uint32_t HELPER(lcdbr)(CPUS390XState *env, uint32_t f1, uint32_t f2)
+uint32_t HELPER(lcebr)(CPUS390XState *env, uint32_t f1, uint32_t f2)
 
 {
 
-    env->fregs[f1].d = float64_chs(env->fregs[f2].d);
+    env->fregs[f1].l.upper = float32_chs(env->fregs[f2].l.upper);
 
-    return set_cc_nz_f64(env->fregs[f1].d);
+    return set_cc_nz_f32(env->fregs[f1].l.upper);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_06465 (y=1) vs devign_14421 (y=0): tok_sim=0.838, cos=0.819

```diff
--- devign_06465
+++ devign_14421
@@ -1,7 +1,7 @@
-static void test_qemu_strtoll_empty(void)
+static void test_qemu_strtoul_max(void)
 
 {
 
-    const char *str = "";
+    char *str = g_strdup_printf("%lu", ULONG_MAX);
 
     char f = 'X';
@@ -9,15 +9,17 @@
     const char *endptr = &f;
 
-    int64_t res = 999;
+    unsigned long res = 999;
 
     int err;
 
-    err = qemu_strtoll(str, &endptr, 0, &res);
+    err = qemu_strtoul(str, &endptr, 0, &res);
 
     g_assert_cmpint(err, ==, 0);
 
-    g_assert_cmpint(res, ==, 0);
+    g_assert_cmpint(res, ==, ULONG_MAX);
 
-    g_assert(endptr == str);
+    g_assert(endptr == str + strlen(str));
+
+    g_free(str);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_03416 (y=0) vs devign_25152 (y=0): tok_sim=0.839, cos=0.990

```diff
--- devign_03416
+++ devign_25152
@@ -1,17 +1,13 @@
-static void avc_luma_hv_qrt_and_aver_dst_4x4_msa(const uint8_t *src_x,
+static void avc_luma_hv_qrt_4w_msa(const uint8_t *src_x, const uint8_t *src_y,
 
-                                                 const uint8_t *src_y,
+                                   int32_t src_stride, uint8_t *dst,
 
-                                                 int32_t src_stride,
-
-                                                 uint8_t *dst,
-
-                                                 int32_t dst_stride)
+                                   int32_t dst_stride, int32_t height)
 
 {
 
+    uint32_t loop_cnt;
+
     v16i8 src_hz0, src_hz1, src_hz2, src_hz3;
-
-    v16u8 dst0, dst1, dst2, dst3;
 
     v16i8 src_vt0, src_vt1, src_vt2, src_vt3, src_vt4;
@@ -23,7 +19,7 @@
     v8i16 hz_out0, hz_out1, vert_out0, vert_out1;
 
-    v8i16 res0, res1;
+    v8i16 out0, out1;
 
-    v16u8 res;
+    v16u8 out;
 
     LD_SB3(&luma_mask_arr[48], 16, mask0, mask1, mask2);
@@ -43,65 +39,83 @@
     XORI_B4_128_SB(src_vt0, src_vt1, src_vt2, src_vt3);
 
-    LD_SB4(src_x, src_stride, src_hz0, src_hz1, src_hz2, src_hz3);
+    for (loop_cnt = (height >> 2); loop_cnt--;) {
 
-    LD_UB4(dst, dst_stride, dst0, dst1, dst2, dst3);
+        LD_SB4(src_x, src_stride, src_hz0, src_hz1, src_hz2, src_hz3);
 
-    XORI_B4_128_SB(src_hz0, src_hz1, src_hz2, src_hz3);
+        src_x += (4 * src_stride);
 
-    hz_out0 = AVC_XOR_VSHF_B_AND_APPLY_6TAP_HORIZ_FILT_SH(src_hz0, src_hz1,
+        XORI_B4_128_SB(src_hz0, src_hz1, src_hz2, src_hz3);
 
-                                                          mask0, mask1, mask2);
+        hz_out0 = AVC_XOR_VSHF_B_AND_APPLY_6TAP_HORIZ_FILT_SH(src_hz0,
 
-    hz_out1 = AVC_XOR_VSHF_B_AND_APPLY_6TAP_HORIZ_FILT_SH(src_hz2, src_hz3,
+                                                              src_hz1, mask0,
 
-                                                          mask0, mask1, mask2);
+                                                              mask1, mask2);
 
-    SRARI_H2_SH(hz_out0, hz_out1, 5);
+        hz_out1 = AVC_XOR_VSHF_B_AND_APPLY_6TAP_HORIZ_FILT_SH(src_hz2,
 
-    SAT_SH2_SH(hz_out0, hz_out1, 7);
+                                                              src_hz3, mask0,
 
-    LD_SB4(src_y, src_stride, src_vt5, src_vt6, src_vt7, src_vt8);
+                                                              mask1, mask2);
 
-    src_vt4 = (v16i8) __msa_insve_w((v4i32) src_vt4, 1, (v4i32) src_vt5);
+        SRARI_H2_SH(hz_out0, hz_out1, 5);
 
-    src_vt5 = (v16i8) __msa_insve_w((v4i32) src_vt5, 1, (v4i32) src_vt6);
+        SAT_SH2_SH(hz_out0, hz_out1, 7);
 
-    src_vt6 = (v16i8) __msa_insve_w((v4i32) src_vt6, 1, (v4i32) src_vt7);
+        LD_SB4(src_y, src_stride, src_vt5, src_vt6, src_vt7, src_vt8);
 
-    src_vt7 = (v16i8) __msa_insve_w((v4i32) src_vt7, 1, (v4i32) src_vt8);
+        src_y += (4 * src_stride);
 
```

- [ ] same function  - [ ] different functions

## devign_13537 (y=1) vs devign_22610 (y=1): tok_sim=0.842, cos=0.961

```diff
--- devign_13537
+++ devign_22610
@@ -1,17 +1,13 @@
 static int get_cluster_offset(BlockDriverState *bs,
 
-                              VmdkExtent *extent,
+                                    VmdkExtent *extent,
 
-                              VmdkMetaData *m_data,
+                                    VmdkMetaData *m_data,
 
-                              uint64_t offset,
+                                    uint64_t offset,
 
-                              bool allocate,
+                                    int allocate,
 
-                              uint64_t *cluster_offset,
-
-                              uint64_t skip_start_sector,
-
-                              uint64_t skip_end_sector)
+                                    uint64_t *cluster_offset)
 
 {
@@ -24,8 +20,4 @@
 
     bool zeroed = false;
-
-    int64_t ret;
-
-    int32_t cluster_sector;
 
     if (m_data) {
@@ -129,21 +121,7 @@
     l2_index = ((offset >> 9) / extent->cluster_sectors) % extent->l2_size;
 
-    cluster_sector = le32_to_cpu(l2_table[l2_index]);
+    *cluster_offset = le32_to_cpu(l2_table[l2_index]);
 
-    if (m_data) {
-
-        m_data->valid = 1;
-
-        m_data->l1_index = l1_index;
-
-        m_data->l2_index = l2_index;
-
-        m_data->l2_offset = l2_offset;
-
-        m_data->l2_cache_entry = &l2_table[l2_index];
-
-    }
-
-    if (extent->has_zero_grain && cluster_sector == VMDK_GTE_ZEROED) {
+    if (extent->has_zero_grain && *cluster_offset == VMDK_GTE_ZEROED) {
 
         zeroed = true;
@@ -151,5 +129,5 @@
     }
 
-    if (!cluster_sector || zeroed) {
+    if (!*cluster_offset || zeroed) {
 
         if (!allocate) {
@@ -159,7 +137,23 @@
         }
 
-        cluster_sector = extent->next_cluster_sector;
+        /* Avoid the L2 tables update for the images that have snapshots. */
 
-        extent->next_cluster_sector += extent->cluster_sectors;
+        *cluster_offset = bdrv_getlength(extent->file);
+
+        if (!extent->compressed) {
+
+            bdrv_truncate(
+
+                extent->file,
+
```

- [ ] same function  - [ ] different functions

## devign_01457 (y=1) vs devign_16339 (y=1): tok_sim=0.844, cos=0.776

```diff
--- devign_01457
+++ devign_16339
@@ -1,19 +1,19 @@
-static void fd_chr_update_read_handler(CharDriverState *chr)
+static void udp_chr_update_read_handler(CharDriverState *chr)
 
 {
 
-    FDCharDriver *s = chr->opaque;
+    NetCharDriver *s = chr->opaque;
 
-    if (s->fd_in_tag) {
+    if (s->tag) {
 
-        g_source_remove(s->fd_in_tag);
+        g_source_remove(s->tag);
 
-        s->fd_in_tag = 0;
+        s->tag = 0;
 
     }
 
-    if (s->fd_in) {
+    if (s->chan) {
 
-        s->fd_in_tag = io_add_watch_poll(s->fd_in, fd_chr_read_poll, fd_chr_read, chr);
+        s->tag = io_add_watch_poll(s->chan, udp_chr_read_poll, udp_chr_read, chr);
 
     }
```

- [ ] same function  - [ ] different functions

## devign_02525 (y=1) vs devign_17397 (y=1): tok_sim=0.844, cos=0.997

```diff
--- devign_02525
+++ devign_17397
@@ -1,3 +1,3 @@
-static inline void RENAME(rgb32tobgr16)(const uint8_t *src, uint8_t *dst, long src_size)
+static inline void RENAME(rgb24tobgr15)(const uint8_t *src, uint8_t *dst, unsigned src_size)
 
 {
@@ -27,5 +27,5 @@
         "movq    %1, %%mm6\n\t"
 
-        ::"m"(red_16mask),"m"(green_16mask));
+        ::"m"(red_15mask),"m"(green_15mask));
 
     mm_end = end - 15;
@@ -41,9 +41,9 @@
         "movd    %1, %%mm0\n\t"
 
-        "movd    4%1, %%mm3\n\t"
+        "movd    3%1, %%mm3\n\t"
 
-        "punpckldq 8%1, %%mm0\n\t"
+        "punpckldq 6%1, %%mm0\n\t"
 
-        "punpckldq 12%1, %%mm3\n\t"
+        "punpckldq 9%1, %%mm3\n\t"
 
         "movq    %%mm0, %%mm1\n\t"
@@ -55,7 +55,7 @@
         "movq    %%mm3, %%mm5\n\t"
 
-        "psllq    $8, %%mm0\n\t"
+        "psllq    $7, %%mm0\n\t"
 
-        "psllq    $8, %%mm3\n\t"
+        "psllq    $7, %%mm3\n\t"
 
         "pand    %%mm7, %%mm0\n\t"
@@ -63,7 +63,7 @@
         "pand    %%mm7, %%mm3\n\t"
 
-        "psrlq    $5, %%mm1\n\t"
+        "psrlq    $6, %%mm1\n\t"
 
-        "psrlq    $5, %%mm4\n\t"
+        "psrlq    $6, %%mm4\n\t"
 
         "pand    %%mm6, %%mm1\n\t"
@@ -93,9 +93,9 @@
         MOVNTQ"    %%mm0, %0\n\t"
 
-        :"=m"(*d):"m"(*s),"m"(blue_16mask):"memory");
+        :"=m"(*d):"m"(*s),"m"(blue_15mask):"memory");
 
         d += 4;
 
-        s += 16;
+        s += 12;
 
     }
@@ -111,7 +111,11 @@
     {
 
-        register int rgb = *(uint32_t*)s; s += 4;
+        const int r= *s++;
 
-        *d++ = ((rgb&0xF8)<<8) + ((rgb&0xFC00)>>5) + ((rgb&0xF80000)>>19);
+        const int g= *s++;
+
+        const int b= *s++;
+
+        *d++ = (b>>3) | ((g&0xF8)<<2) | ((r&0xF8)<<7);
 
     }
```

- [ ] same function  - [ ] different functions

## devign_07615 (y=1) vs devign_23604 (y=0): tok_sim=0.847, cos=0.962

```diff
--- devign_07615
+++ devign_23604
@@ -5,11 +5,7 @@
 {
 
-    int idx = 0;
-
-    BlockDriverState *new_bs = NULL;
-
-    Error *local_err;
-
-    char *desc = NULL;
+    int fd, idx = 0;
+
+    char desc[BUF_SIZE];
 
     int64_t total_size = 0, filesize;
@@ -27,5 +23,5 @@
     bool flat, split, compress;
 
-    GString *ext_desc_lines;
+    char ext_desc_lines[BUF_SIZE] = "";
 
     char path[PATH_MAX], prefix[PATH_MAX], postfix[PATH_MAX];
@@ -43,6 +39,4 @@
     bool zeroed_grain = false;
 
-    uint32_t desc_offset = 0, desc_len;
-
     const char desc_template[] =
 
@@ -51,7 +45,7 @@
         "version=1\n"
 
-        "CID=%" PRIx32 "\n"
-
-        "parentCID=%" PRIx32 "\n"
+        "CID=%x\n"
+
+        "parentCID=%x\n"
 
         "createType=\"%s\"\n"
@@ -77,5 +71,5 @@
         "ddb.geometry.cylinders = \"%" PRId64 "\"\n"
 
-        "ddb.geometry.heads = \"%" PRIu32 "\"\n"
+        "ddb.geometry.heads = \"%d\"\n"
 
         "ddb.geometry.sectors = \"63\"\n"
@@ -83,9 +77,275 @@
         "ddb.adapterType = \"%s\"\n";
 
-    ext_desc_lines = g_string_new(NULL);
-
     if (filename_decompose(filename, path, prefix, postfix, PATH_MAX, errp)) {
 
-        ret = -EINVAL;
+        return -EINVAL;
+
+    }
+
+    /* Read out options */
+
+    while (options && options->name) {
+
+        if (!strcmp(options->name, BLOCK_OPT_SIZE)) {
+
+            total_size = options->value.n;
+
+        } else if (!strcmp(options->name, BLOCK_OPT_ADAPTER_TYPE)) {
+
+            adapter_type = options->value.s;
+
+        } else if (!strcmp(options->name, BLOCK_OPT_BACKING_FILE)) {
+
+            backing_file = options->value.s;
+
+        } else if (!strcmp(options->name, BLOCK_OPT_COMPAT6)) {
+
+            flags |= options->value.n ? BLOCK_FLAG_COMPAT6 : 0;
```

- [ ] same function  - [ ] different functions

## devign_03040 (y=0) vs devign_18785 (y=0): tok_sim=0.850, cos=0.869

```diff
--- devign_03040
+++ devign_18785
@@ -1,9 +1,9 @@
-static int qemu_suspend_requested(void)
+static int qemu_reset_requested(void)
 
 {
 
-    int r = suspend_requested;
+    int r = reset_requested;
 
-    suspend_requested = 0;
+    reset_requested = 0;
 
     return r;
```

- [ ] same function  - [ ] different functions

## devign_02802 (y=0) vs devign_10787 (y=1): tok_sim=0.852, cos=0.972

```diff
--- devign_02802
+++ devign_10787
@@ -1,3 +1,3 @@
-static inline void RENAME(rgb15to32)(const uint8_t *src, uint8_t *dst, long src_size)
+static inline void RENAME(rgb16to32)(const uint8_t *src, uint8_t *dst, int src_size)
 
 {
@@ -5,17 +5,11 @@
     const uint16_t *end;
 
-#if COMPILE_TEMPLATE_MMX
-
     const uint16_t *mm_end;
-
-#endif
 
     uint8_t *d = dst;
 
-    const uint16_t *s = (const uint16_t *)src;
+    const uint16_t *s = (const uint16_t*)src;
 
     end = s + src_size/2;
-
-#if COMPILE_TEMPLATE_MMX
 
     __asm__ volatile(PREFETCH"    %0"::"m"(*s):"memory");
@@ -47,7 +41,7 @@
             "psllq         $3, %%mm0    \n\t"
 
-            "psrlq         $2, %%mm1    \n\t"
+            "psrlq         $3, %%mm1    \n\t"
 
-            "psrlq         $7, %%mm2    \n\t"
+            "psrlq         $8, %%mm2    \n\t"
 
             PACK_RGB32
@@ -55,5 +49,5 @@
             :"=m"(*d)
 
-            :"m"(*s),"m"(mask15b),"m"(mask15g),"m"(mask15r)
+            :"m"(*s),"m"(mask16b),"m"(mask16g),"m"(mask16r)
 
             :"memory");
@@ -69,6 +63,4 @@
     __asm__ volatile(EMMS:::"memory");
 
-#endif
-
     while (s < end) {
 
@@ -77,25 +69,11 @@
         bgr = *s++;
 
-#if HAVE_BIGENDIAN
+        *d++ = (bgr&0x1F)<<3;
+
+        *d++ = (bgr&0x7E0)>>3;
+
+        *d++ = (bgr&0xF800)>>8;
 
         *d++ = 255;
-
-        *d++ = (bgr&0x7C00)>>7;
-
-        *d++ = (bgr&0x3E0)>>2;
-
-        *d++ = (bgr&0x1F)<<3;
-
-#else
-
-        *d++ = (bgr&0x1F)<<3;
-
-        *d++ = (bgr&0x3E0)>>2;
-
-        *d++ = (bgr&0x7C00)>>7;
-
-        *d++ = 255;
-
-#endif
 
```

- [ ] same function  - [ ] different functions

## devign_02809 (y=0) vs devign_22328 (y=0): tok_sim=0.852, cos=0.963

```diff
--- devign_02809
+++ devign_22328
@@ -1,3 +1,3 @@
-static void t_gen_asr(TCGv d, TCGv a, TCGv b)
+static void t_gen_lsl(TCGv d, TCGv a, TCGv b)
 
 {
@@ -7,9 +7,7 @@
     t0 = tcg_temp_new(TCG_TYPE_TL);
 
-    t_31 = tcg_temp_new(TCG_TYPE_TL);
+    t_31 = tcg_const_tl(31);
 
-    tcg_gen_sar_tl(d, a, b);
-
-    tcg_gen_movi_tl(t_31, 31);
+    tcg_gen_shl_tl(d, a, b);
 
     tcg_gen_sub_tl(t0, t_31, b);
@@ -17,5 +15,7 @@
     tcg_gen_sar_tl(t0, t0, t_31);
 
-    tcg_gen_or_tl(d, d, t0);
+    tcg_gen_and_tl(t0, t0, d);
+
+    tcg_gen_xor_tl(d, d, t0);
 
     tcg_temp_free(t0);
```

- [ ] same function  - [ ] different functions

## devign_10985 (y=0) vs devign_21099 (y=0): tok_sim=0.853, cos=0.952

```diff
--- devign_10985
+++ devign_21099
@@ -1,5 +1,5 @@
-static uint64_t unassigned_mem_read(void *opaque, target_phys_addr_t addr,
+static void unassigned_mem_write(void *opaque, hwaddr addr,
 
-                                    unsigned size)
+                                 uint64_t val, unsigned size)
 
 {
@@ -7,5 +7,5 @@
 #ifdef DEBUG_UNASSIGNED
 
-    printf("Unassigned mem read " TARGET_FMT_plx "\n", addr);
+    printf("Unassigned mem write " TARGET_FMT_plx " = 0x%"PRIx64"\n", addr, val);
 
 #endif
@@ -13,9 +13,7 @@
 #if defined(TARGET_ALPHA) || defined(TARGET_SPARC) || defined(TARGET_MICROBLAZE)
 
-    cpu_unassigned_access(cpu_single_env, addr, 0, 0, 0, size);
+    cpu_unassigned_access(cpu_single_env, addr, 1, 0, 0, size);
 
 #endif
 
-    return 0;
-
 }
```

- [ ] same function  - [ ] different functions

## devign_05091 (y=0) vs devign_23240 (y=0): tok_sim=0.855, cos=0.861

```diff
--- devign_05091
+++ devign_23240
@@ -1,7 +1,7 @@
-static void test_qemu_strtoull_max(void)
+static void test_qemu_strtoul_overflow(void)
 
 {
 
-    char *str = g_strdup_printf("%llu", ULLONG_MAX);
+    const char *str = "99999999999999999999999999999999999999999999";
 
     char f = 'X';
@@ -9,17 +9,15 @@
     const char *endptr = &f;
 
-    uint64_t res = 999;
+    unsigned long res = 999;
 
     int err;
 
-    err = qemu_strtoull(str, &endptr, 0, &res);
+    err = qemu_strtoul(str, &endptr, 0, &res);
 
-    g_assert_cmpint(err, ==, 0);
+    g_assert_cmpint(err, ==, -ERANGE);
 
-    g_assert_cmpint(res, ==, ULLONG_MAX);
+    g_assert_cmpint(res, ==, ULONG_MAX);
 
     g_assert(endptr == str + strlen(str));
 
-    g_free(str);
-
 }
```

- [ ] same function  - [ ] different functions

## devign_10310 (y=0) vs devign_12413 (y=0): tok_sim=0.857, cos=0.883

```diff
--- devign_10310
+++ devign_12413
@@ -1,3 +1,3 @@
-static av_cold int raw_encode_close(AVCodecContext *avctx)
+static av_cold int ffv1_encode_close(AVCodecContext *avctx)
 
 {
@@ -5,4 +5,6 @@
     av_frame_free(&avctx->coded_frame);
 
+    ffv1_close(avctx);
+
     return 0;
 
```

- [ ] same function  - [ ] different functions

## devign_05924 (y=0) vs devign_10996 (y=0): tok_sim=0.857, cos=0.935

```diff
--- devign_05924
+++ devign_10996
@@ -1,7 +1,7 @@
-static void h264_h_loop_filter_chroma_intra_c(uint8_t *pix, int stride, int alpha, int beta)
+static void h264_h_loop_filter_luma_c(uint8_t *pix, int stride, int alpha, int beta, int8_t *tc0)
 
 {
 
-    h264_loop_filter_chroma_intra_c(pix, 1, stride, alpha, beta);
+    h264_loop_filter_luma_c(pix, 1, stride, alpha, beta, tc0);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_08509 (y=1) vs devign_12151 (y=0): tok_sim=0.857, cos=0.955

```diff
--- devign_08509
+++ devign_12151
@@ -3,5 +3,5 @@
 {
 
-    while (aio_poll(ctx, true)) {
+    while (qemu_aio_wait()) {
 
         /* Do nothing */
```

- [ ] same function  - [ ] different functions

## devign_07627 (y=1) vs devign_19946 (y=0): tok_sim=0.860, cos=0.942

```diff
--- devign_07627
+++ devign_19946
@@ -1,7 +1,11 @@
-BlockDriverAIOCB *bdrv_aio_readv(BlockDriverState *bs, int64_t sector_num,
-                                 QEMUIOVector *iov, int nb_sectors,
-                                 BlockDriverCompletionFunc *cb, void *opaque)
+static BlockDriverAIOCB *raw_aio_readv(BlockDriverState *bs,
+
+    int64_t sector_num, QEMUIOVector *qiov, int nb_sectors,
+
+    BlockDriverCompletionFunc *cb, void *opaque)
+
 {
-    return bdrv_aio_rw_vector(bs, sector_num, iov, nb_sectors,
-                              cb, opaque, 0);
+
+    return bdrv_aio_readv(bs->file, sector_num, qiov, nb_sectors, cb, opaque);
+
 }
```

- [ ] same function  - [ ] different functions

## devign_12632 (y=0) vs devign_26128 (y=0): tok_sim=0.861, cos=0.721

```diff
--- devign_12632
+++ devign_26128
@@ -1,5 +1,5 @@
-static void qmp_input_type_int64(Visitor *v, const char *name, int64_t *obj,
+static void qmp_input_type_str(Visitor *v, const char *name, char **obj,
 
-                                 Error **errp)
+                               Error **errp)
 
 {
@@ -9,5 +9,7 @@
     QObject *qobj = qmp_input_get_object(qiv, name, true, errp);
 
-    QInt *qint;
+    QString *qstr;
+
+    *obj = NULL;
 
     if (!qobj) {
@@ -17,11 +19,11 @@
     }
 
-    qint = qobject_to_qint(qobj);
+    qstr = qobject_to_qstring(qobj);
 
-    if (!qint) {
+    if (!qstr) {
 
         error_setg(errp, QERR_INVALID_PARAMETER_TYPE, name ? name : "null",
 
-                   "integer");
+                   "string");
 
         return;
@@ -29,5 +31,5 @@
     }
 
-    *obj = qint_get_int(qint);
+    *obj = g_strdup(qstring_get_str(qstr));
 
 }
```

- [ ] same function  - [ ] different functions

## devign_10428 (y=1) vs devign_13235 (y=1): tok_sim=0.866, cos=0.887

```diff
--- devign_10428
+++ devign_13235
@@ -1,3 +1,3 @@
-static void gen_slbmte(DisasContext *ctx)
+static void gen_tlbli_6xx(DisasContext *ctx)
 
 {
@@ -5,5 +5,5 @@
 #if defined(CONFIG_USER_ONLY)
 
-    gen_inval_exception(ctx, POWERPC_EXCP_PRIV_REG);
+    gen_inval_exception(ctx, POWERPC_EXCP_PRIV_OPC);
 
 #else
@@ -11,5 +11,5 @@
     if (unlikely(ctx->pr)) {
 
-        gen_inval_exception(ctx, POWERPC_EXCP_PRIV_REG);
+        gen_inval_exception(ctx, POWERPC_EXCP_PRIV_OPC);
 
         return;
@@ -17,7 +17,5 @@
     }
 
-    gen_helper_store_slb(cpu_env, cpu_gpr[rB(ctx->opcode)],
-
-                         cpu_gpr[rS(ctx->opcode)]);
+    gen_helper_6xx_tlbi(cpu_env, cpu_gpr[rB(ctx->opcode)]);
 
 #endif
```

- [ ] same function  - [ ] different functions

## devign_00599 (y=0) vs devign_06866 (y=0): tok_sim=0.866, cos=0.880

```diff
--- devign_00599
+++ devign_06866
@@ -1,3 +1,3 @@
-static int write_f(int argc, char **argv)
+static int write_f(BlockBackend *blk, int argc, char **argv)
 
 {
@@ -5,9 +5,11 @@
     struct timeval t1, t2;
 
-    int Cflag = 0, pflag = 0, qflag = 0, bflag = 0;
+    int Cflag = 0, pflag = 0, qflag = 0, bflag = 0, Pflag = 0, zflag = 0;
+
+    int cflag = 0;
 
     int c, cnt;
 
-    char *buf;
+    char *buf = NULL;
 
     int64_t offset;
@@ -21,5 +23,5 @@
     int pattern = 0xcd;
 
-    while ((c = getopt(argc, argv, "bCpP:q")) != EOF) {
+    while ((c = getopt(argc, argv, "bcCpP:qz")) != EOF) {
 
         switch (c) {
@@ -31,4 +33,10 @@
             break;
 
+        case 'c':
+
+            cflag = 1;
+
+            break;
+
         case 'C':
 
@@ -45,4 +53,6 @@
         case 'P':
 
+            Pflag = 1;
+
             pattern = parse_pattern(optarg);
 
@@ -61,7 +71,13 @@
             break;
 
+        case 'z':
+
+            zflag = 1;
+
+            break;
+
         default:
 
-            return command_usage(&write_cmd);
+            return qemuio_command_usage(&write_cmd);
 
         }
@@ -71,11 +87,19 @@
     if (optind != argc - 2) {
 
-        return command_usage(&write_cmd);
-
-    }
-
-    if (bflag && pflag) {
-
-        printf("-b and -p cannot be specified at the same time\n");
+        return qemuio_command_usage(&write_cmd);
+
+    }
+
+    if (bflag + pflag + zflag > 1) {
+
+        printf("-b, -p, or -z cannot be specified at the same time\n");
+
+        return 0;
```

- [ ] same function  - [ ] different functions

## devign_01420 (y=1) vs devign_07395 (y=1): tok_sim=0.868, cos=0.719

```diff
--- devign_01420
+++ devign_07395
@@ -1,3 +1,3 @@
-static target_long monitor_get_reg(const struct MonitorDef *md, int val)
+static target_long monitor_get_tbu (const struct MonitorDef *md, int val)
 
 {
@@ -9,5 +9,5 @@
         return 0;
 
-    return env->regwptr[val];
+    return cpu_ppc_load_tbu(env);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_01420 (y=1) vs devign_18078 (y=1): tok_sim=0.868, cos=0.710

```diff
--- devign_01420
+++ devign_18078
@@ -1,3 +1,3 @@
-static target_long monitor_get_reg(const struct MonitorDef *md, int val)
+static target_long monitor_get_psr (const struct MonitorDef *md, int val)
 
 {
@@ -9,5 +9,5 @@
         return 0;
 
-    return env->regwptr[val];
+    return GET_PSR(env);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_05446 (y=0) vs devign_17372 (y=1): tok_sim=0.869, cos=0.962

```diff
--- devign_05446
+++ devign_17372
@@ -23,11 +23,13 @@
     }
 
-    if (ap && ap->image_format)
+    if (ap->image_format)
 
         s->img_fmt = ap->image_format;
 
-    strcpy(s->path, s1->filename);
+    pstrcpy(s->path, sizeof(s->path), s1->filename);
 
     s->img_number = 0;
+
+    s->img_count = 0;
 
     /* find format */
@@ -41,15 +43,11 @@
         s->is_pipe = 1;
 
-    if (!ap || !ap->frame_rate) {
+    if (!ap->time_base.num) {
 
-        st->codec.frame_rate      = 25;
-
-        st->codec.frame_rate_base = 1;
+        st->codec->time_base= (AVRational){1,25};
 
     } else {
 
-        st->codec.frame_rate      = ap->frame_rate;
-
-        st->codec.frame_rate_base = ap->frame_rate_base;
+        st->codec->time_base= ap->time_base;
 
     }
@@ -61,4 +59,8 @@
             goto fail;
 
+        s->img_first = first_index;
+
+        s->img_last = last_index;
+
         s->img_number = first_index;
 
@@ -67,9 +69,5 @@
         st->start_time = 0;
 
-        st->duration = ((int64_t)AV_TIME_BASE *
-
-                        (last_index - first_index + 1) *
-
-                        st->codec.frame_rate_base) / st->codec.frame_rate;
+        st->duration = last_index - first_index + 1;
 
         if (get_frame_filename(buf, sizeof(buf), s->path, s->img_number) < 0)
@@ -103,15 +101,15 @@
     }
 
-    st->codec.codec_type = CODEC_TYPE_VIDEO;
+    st->codec->codec_type = CODEC_TYPE_VIDEO;
 
-    st->codec.codec_id = CODEC_ID_RAWVIDEO;
+    st->codec->codec_id = CODEC_ID_RAWVIDEO;
 
-    st->codec.width = s->width;
+    st->codec->width = s->width;
 
-    st->codec.height = s->height;
+    st->codec->height = s->height;
 
-    st->codec.pix_fmt = s->pix_fmt;
+    st->codec->pix_fmt = s->pix_fmt;
 
-    s->img_size = avpicture_get_size(s->pix_fmt, s->width, s->height);
+    s->img_size = avpicture_get_size(s->pix_fmt, (s->width+15)&(~15), (s->height+15)&(~15));
 
     return 0;
@@ -127,5 +125,5 @@
```

- [ ] same function  - [ ] different functions

## devign_11575 (y=0) vs devign_12274 (y=1): tok_sim=0.869, cos=0.968

```diff
--- devign_11575
+++ devign_12274
@@ -7,9 +7,9 @@
     int compno;
 
-    if (s->buf_end - s->buf < 1)
+    if (bytestream2_get_bytes_left(&s->g) < 1)
 
-        return AVERROR(EINVAL);
+        return AVERROR_INVALIDDATA;
 
-    compno              = bytestream_get_byte(&s->buf);
+    compno              = bytestream2_get_byteu(&s->g);
 
     properties[compno] |= HAD_QCC;
```

- [ ] same function  - [ ] different functions

## devign_06766 (y=1) vs devign_18209 (y=1): tok_sim=0.871, cos=0.820

```diff
--- devign_06766
+++ devign_18209
@@ -1,9 +1,9 @@
-static void put_uint32(QEMUFile *f, void *pv, size_t size)
+static void put_buffer(QEMUFile *f, void *pv, size_t size)
 
 {
 
-    uint32_t *v = pv;
+    uint8_t *v = pv;
 
-    qemu_put_be32s(f, v);
+    qemu_put_buffer(f, v, size);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_10014 (y=0) vs devign_24367 (y=1): tok_sim=0.872, cos=0.803

```diff
--- devign_10014
+++ devign_24367
@@ -1,3 +1,3 @@
-static int write_l1_entry(BlockDriverState *bs, int l1_index)
+static int write_reftable_entry(BlockDriverState *bs, int rt_index)
 
 {
@@ -5,15 +5,15 @@
     BDRVQcowState *s = bs->opaque;
 
-    uint64_t buf[L1_ENTRIES_PER_SECTOR];
+    uint64_t buf[RT_ENTRIES_PER_SECTOR];
 
-    int l1_start_index;
+    int rt_start_index;
 
     int i, ret;
 
-    l1_start_index = l1_index & ~(L1_ENTRIES_PER_SECTOR - 1);
+    rt_start_index = rt_index & ~(RT_ENTRIES_PER_SECTOR - 1);
 
-    for (i = 0; i < L1_ENTRIES_PER_SECTOR; i++) {
+    for (i = 0; i < RT_ENTRIES_PER_SECTOR; i++) {
 
-        buf[i] = cpu_to_be64(s->l1_table[l1_start_index + i]);
+        buf[i] = cpu_to_be64(s->refcount_table[rt_start_index + i]);
 
     }
@@ -21,7 +21,9 @@
     ret = qcow2_pre_write_overlap_check(bs,
 
-            QCOW2_OL_DEFAULT & ~QCOW2_OL_ACTIVE_L1,
+            QCOW2_OL_DEFAULT & ~QCOW2_OL_REFCOUNT_TABLE,
 
-            s->l1_table_offset + 8 * l1_start_index, sizeof(buf));
+            s->refcount_table_offset + rt_start_index * sizeof(uint64_t),
+
+            sizeof(buf));
 
     if (ret < 0) {
@@ -31,9 +33,9 @@
     }
 
-    BLKDBG_EVENT(bs->file, BLKDBG_L1_UPDATE);
+    BLKDBG_EVENT(bs->file, BLKDBG_REFTABLE_UPDATE);
 
-    ret = bdrv_pwrite_sync(bs->file, s->l1_table_offset + 8 * l1_start_index,
+    ret = bdrv_pwrite_sync(bs->file, s->refcount_table_offset +
 
-        buf, sizeof(buf));
+            rt_start_index * sizeof(uint64_t), buf, sizeof(buf));
 
     if (ret < 0) {
```

- [ ] same function  - [ ] different functions

## devign_08636 (y=0) vs devign_17636 (y=0): tok_sim=0.872, cos=0.924

```diff
--- devign_08636
+++ devign_17636
@@ -1,11 +1,13 @@
-static BlockDriverAIOCB *raw_aio_writev(BlockDriverState *bs,
+static BlockAIOCB *raw_aio_readv(BlockDriverState *bs,
 
-    int64_t sector_num, QEMUIOVector *qiov, int nb_sectors,
+        int64_t sector_num, QEMUIOVector *qiov, int nb_sectors,
 
-    BlockDriverCompletionFunc *cb, void *opaque)
+        BlockCompletionFunc *cb, void *opaque)
 
 {
 
-    return bdrv_aio_writev(bs->file, sector_num, qiov, nb_sectors, cb, opaque);
+    return raw_aio_submit(bs, sector_num, qiov, nb_sectors,
+
+                          cb, opaque, QEMU_AIO_READ);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_07565 (y=0) vs devign_20840 (y=1): tok_sim=0.874, cos=0.965

```diff
--- devign_07565
+++ devign_20840
@@ -7,5 +7,5 @@
 {
 
-    Visitor *v;
+    OptsVisitor *ov;
 
     QCryptoBlockCreateOptions *ret = NULL;
@@ -17,7 +17,9 @@
     ret->format = format;
 
-    v = opts_visitor_new(opts);
+    ov = opts_visitor_new(opts);
 
-    visit_start_struct(v, NULL, NULL, 0, &local_err);
+    visit_start_struct(opts_get_visitor(ov),
+
+                       NULL, NULL, 0, &local_err);
 
     if (local_err) {
@@ -33,5 +35,5 @@
         visit_type_QCryptoBlockCreateOptionsLUKS_members(
 
-            v, &ret->u.luks, &local_err);
+            opts_get_visitor(ov), &ret->u.luks, &local_err);
 
         break;
@@ -45,11 +47,9 @@
     }
 
-    if (!local_err) {
+    error_propagate(errp, local_err);
 
-        visit_check_struct(v, &local_err);
+    local_err = NULL;
 
-    }
-
-    visit_end_struct(v, NULL);
+    visit_end_struct(opts_get_visitor(ov), &local_err);
 
  out:
@@ -65,5 +65,5 @@
     }
 
-    visit_free(v);
+    opts_visitor_cleanup(ov);
 
     return ret;
```

- [ ] same function  - [ ] different functions

## devign_02853 (y=1) vs devign_20997 (y=0): tok_sim=0.875, cos=0.961

```diff
--- devign_02853
+++ devign_20997
@@ -5,5 +5,9 @@
 {
 
-    if (host_memory_backend_is_mapped(MEMORY_BACKEND(val))) {
+    MemoryRegion *mr;
+
+    mr = host_memory_backend_get_memory(MEMORY_BACKEND(val), &error_abort);
+
+    if (memory_region_is_mapped(mr)) {
 
         char *path = object_get_canonical_path_component(val);
```

- [ ] same function  - [ ] different functions

## devign_06465 (y=1) vs devign_13136 (y=1): tok_sim=0.875, cos=0.845

```diff
--- devign_06465
+++ devign_13136
@@ -1,7 +1,7 @@
-static void test_qemu_strtoll_empty(void)
+static void test_qemu_strtoul_invalid(void)
 
 {
 
-    const char *str = "";
+    const char *str = "   xxxx  \t abc";
 
     char f = 'X';
@@ -9,13 +9,11 @@
     const char *endptr = &f;
 
-    int64_t res = 999;
+    unsigned long res = 999;
 
     int err;
 
-    err = qemu_strtoll(str, &endptr, 0, &res);
+    err = qemu_strtoul(str, &endptr, 0, &res);
 
     g_assert_cmpint(err, ==, 0);
-
-    g_assert_cmpint(res, ==, 0);
 
     g_assert(endptr == str);
```

- [ ] same function  - [ ] different functions

## devign_00508 (y=0) vs devign_20817 (y=0): tok_sim=0.875, cos=0.911

```diff
--- devign_00508
+++ devign_20817
@@ -1,7 +1,7 @@
-uint32_t ldl_be_phys(target_phys_addr_t addr)
+uint32_t ldl_phys(target_phys_addr_t addr)
 
 {
 
-    return ldl_phys_internal(addr, DEVICE_BIG_ENDIAN);
+    return ldl_phys_internal(addr, DEVICE_NATIVE_ENDIAN);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_06465 (y=1) vs devign_13182 (y=0): tok_sim=0.875, cos=0.808

```diff
--- devign_06465
+++ devign_13182
@@ -1,7 +1,7 @@
-static void test_qemu_strtoll_empty(void)
+static void test_qemu_strtoul_underflow(void)
 
 {
 
-    const char *str = "";
+    const char *str = "-99999999999999999999999999999999999999999999";
 
     char f = 'X';
@@ -9,15 +9,15 @@
     const char *endptr = &f;
 
-    int64_t res = 999;
+    unsigned long res = 999;
 
     int err;
 
-    err = qemu_strtoll(str, &endptr, 0, &res);
+    err  = qemu_strtoul(str, &endptr, 0, &res);
 
-    g_assert_cmpint(err, ==, 0);
+    g_assert_cmpint(err, ==, -ERANGE);
 
-    g_assert_cmpint(res, ==, 0);
+    g_assert_cmpint(res, ==, -1ul);
 
-    g_assert(endptr == str);
+    g_assert(endptr == str + strlen(str));
 
 }
```

- [ ] same function  - [ ] different functions

## devign_11490 (y=1) vs devign_21128 (y=1): tok_sim=0.875, cos=0.639

```diff
--- devign_11490
+++ devign_21128
@@ -1,7 +1,7 @@
-void OPPROTO op_subfco (void)
+void OPPROTO op_addo (void)
 
 {
 
-    do_subfco();
+    do_addo();
 
     RETURN();
```

- [ ] same function  - [ ] different functions

## devign_01629 (y=0) vs devign_20817 (y=0): tok_sim=0.875, cos=0.850

```diff
--- devign_01629
+++ devign_20817
@@ -1,7 +1,7 @@
-uint32_t lduw_phys(target_phys_addr_t addr)
+uint32_t ldl_phys(target_phys_addr_t addr)
 
 {
 
-    return lduw_phys_internal(addr, DEVICE_NATIVE_ENDIAN);
+    return ldl_phys_internal(addr, DEVICE_NATIVE_ENDIAN);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_04577 (y=0) vs devign_22827 (y=0): tok_sim=0.876, cos=0.950

```diff
--- devign_04577
+++ devign_22827
@@ -1,13 +1,11 @@
-void ff_put_h264_qpel16_mc33_msa(uint8_t *dst, const uint8_t *src,
+void ff_put_h264_qpel4_mc13_msa(uint8_t *dst, const uint8_t *src,
 
-                                 ptrdiff_t stride)
+                                ptrdiff_t stride)
 
 {
 
-    avc_luma_hv_qrt_16w_msa(src + stride - 2,
+    avc_luma_hv_qrt_4w_msa(src + stride - 2,
 
-                            src - (stride * 2) +
-
-                            sizeof(uint8_t), stride, dst, stride, 16);
+                           src - (stride * 2), stride, dst, stride, 4);
 
 }
```

- [ ] same function  - [ ] different functions

## devign_13235 (y=1) vs devign_13909 (y=1): tok_sim=0.877, cos=0.848

```diff
--- devign_13235
+++ devign_13909
@@ -1,3 +1,3 @@
-static void gen_tlbli_6xx(DisasContext *ctx)
+static void gen_slbia(DisasContext *ctx)
 
 {
@@ -17,5 +17,5 @@
     }
 
-    gen_helper_6xx_tlbi(cpu_env, cpu_gpr[rB(ctx->opcode)]);
+    gen_helper_slbia(cpu_env);
 
 #endif
```

- [ ] same function  - [ ] different functions
