"""Install (or remove) the question-relative selection hook in SECOND.

Usage, from lmms-eval-vicuna/:
  python audit/second_qr/apply_qr_patch.py            # install
  python audit/second_qr/apply_qr_patch.py --revert   # restore the backup

Install copies second_qr.py to lmms_eval/second_qr.py and makes four small edits to
LLaVA-NeXT/llava/model/language_model/llava_recursion.py (backup: *.pre_qr_backup).
With SECOND_QR_SIGNAL unset the patched code takes the original path everywhere.
"""
import py_compile
import shutil
import sys
from pathlib import Path

TARGET = Path("LLaVA-NeXT/llava/model/language_model/llava_recursion.py")
BACKUP = TARGET.with_suffix(".py.pre_qr_backup")
MODULE_SRC = Path(__file__).with_name("second_qr.py")
MODULE_DST = Path("lmms_eval/second_qr.py")
MARK = "# QR_SELECTION_HOOK"

EDITS = [
    # 1. import
    (
        "from lmms_eval.recursion_utils import *\n",
        "from lmms_eval.recursion_utils import *\nfrom lmms_eval import second_qr  " + MARK + "\n",
    ),
    # 2. per-call setup, before the first reset (reset_image_mask() clears self.pad_mask)
    (
        "        self.reset_image_mask() \n        final_token = []\n",
        "        " + MARK + ": configuration, padding geometry, generic prompt\n"
        "        qr_cfg = second_qr.QRConfig.from_env()\n"
        "        qr_pad_mask = dict(getattr(self, \"pad_mask\", None) or {})\n"
        "        qr_prompt_len = input_ids.shape[1]\n"
        "        qr_generic_ids = None\n"
        "        if qr_cfg.needs_generic:\n"
        "            qr_generic_ids = tokenizer_image_token(\n"
        "                second_qr.build_generic_prompt(question_input[0]), tokenizer, return_tensors=\"pt\"\n"
        "            ).unsqueeze(0).to(input_ids.device)\n"
        "\n"
        "        self.reset_image_mask() \n        final_token = []\n",
    ),
    # 3. question attention (+ generic-prompt attention on the same image and masks)
    (
        "                    select_token=None,\n                )\n\n"
        "                if self.attention_thresholding_type == \"layer_mean\":\n",
        "                    select_token=None,\n                )\n\n"
        "                " + MARK + ": must run before the selector below writes the next stage's mask\n"
        "                qr_active = qr_cfg.enabled and self.attention_thresholding_type == \"attn_topk\"\n"
        "                if qr_active:\n"
        "                    qr_layout = second_qr.stage_layout(\n"
        "                        self, tokenizer, question_input[0], self.stages, stage, self.image_mask,\n"
        "                        seq_len=cont[\"attentions\"][0][0].shape[-1], n_text_ids=input_ids.shape[1],\n"
        "                    )\n"
        "                    qr_q = second_qr.answer_token_attention(cont, qr_cfg.layers)\n"
        "                    qr_g = None\n"
        "                    if qr_cfg.needs_generic and stage >= qr_cfg.min_source_stage:\n"
        "                        qr_ids = torch.cat([qr_generic_ids, input_ids[:, qr_prompt_len:]], dim=-1)\n"
        "                        qr_out = self.generate(\n"
        "                            qr_ids,\n"
        "                            attention_mask=None if attention_mask is None else torch.ones(\n"
        "                                qr_ids.shape, dtype=attention_mask.dtype, device=attention_mask.device\n"
        "                            ),\n"
        "                            pad_token_id=pad_token_ids,\n"
        "                            images=images,\n"
        "                            image_sizes=gen_kwargs[\"image_sizes\"],\n"
        "                            do_sample=True if gen_kwargs[\"temperature\"] > 0 else False,\n"
        "                            temperature=gen_kwargs[\"temperature\"],\n"
        "                            top_p=gen_kwargs[\"top_p\"],\n"
        "                            num_beams=gen_kwargs[\"num_beams\"],\n"
        "                            max_new_tokens=1,\n"
        "                            generation_type=self.generation_type,\n"
        "                            return_dict_in_generate=True,\n"
        "                            output_attentions=True,\n"
        "                            output_scores=True,\n"
        "                            downsampled_images=downsampled_images,\n"
        "                            image_mask=self.image_mask,\n"
        "                            audit_mask_trace=None,\n"
        "                            audit_provenance_trace=None,\n"
        "                            audit_forward_stage=stage,\n"
        "                        )\n"
        "                        second_qr.stage_layout(\n"
        "                            self, tokenizer, question_input[0], self.stages, stage, self.image_mask,\n"
        "                            seq_len=qr_out[\"attentions\"][0][0].shape[-1], n_text_ids=qr_ids.shape[1],\n"
        "                        )\n"
        "                        qr_g = second_qr.answer_token_attention(qr_out, qr_cfg.layers)\n"
        "                        del qr_out\n"
        "\n"
        "                if self.attention_thresholding_type == \"layer_mean\":\n",
    ),
    # 4. use SECOND's own budget, QR's ranking
    (
        "                    if audit_condition is None:\n"
        "                        self.image_mask[target_stage] = proposed_mask\n"
        "                    else:\n"
        "                        applied_mask = applied_selection_mask(audit_condition, proposed_mask)\n",
        "                    selected_mask = proposed_mask\n"
        "                    if qr_active:  " + MARK + "\n"
        "                        selected_mask, qr_diag = second_qr.qr_transition(\n"
        "                            qr_cfg, qr_layout, qr_q, qr_g, calculated_threshold, qr_pad_mask, proposed_mask\n"
        "                        )\n"
        "                        second_qr.dump_transition(qr_cfg, audit_sample_id, token_idx, stage, target_stage, qr_diag)\n"
        "                    if audit_condition is None:\n"
        "                        self.image_mask[target_stage] = selected_mask\n"
        "                    else:\n"
        "                        applied_mask = applied_selection_mask(audit_condition, selected_mask)\n",
    ),
]


def main():
    if not TARGET.exists():
        sys.exit("run this from lmms-eval-vicuna/ (llava_recursion.py not found)")
    if "--revert" in sys.argv:
        if not BACKUP.exists():
            sys.exit("no backup found; nothing to revert")
        shutil.copy2(BACKUP, TARGET)
        MODULE_DST.unlink(missing_ok=True)
        print(f"restored {TARGET} from {BACKUP.name}; removed {MODULE_DST}")
        return
    text = TARGET.read_text()
    if MARK in text:
        sys.exit("already installed (use --revert first to reinstall)")
    for i, (old, new) in enumerate(EDITS, 1):
        if text.count(old) != 1:
            sys.exit(f"edit {i}: expected the anchor exactly once, found {text.count(old)}; file differs from the "
                     "audited version, nothing was changed")
        text = text.replace(old, new)
    shutil.copy2(TARGET, BACKUP)
    TARGET.write_text(text)
    shutil.copy2(MODULE_SRC, MODULE_DST)
    py_compile.compile(str(TARGET), doraise=True)
    py_compile.compile(str(MODULE_DST), doraise=True)
    print(f"installed: {MODULE_DST}, 4 edits in {TARGET} (backup {BACKUP.name})")
    print("QR stays off until SECOND_QR_SIGNAL=direct|relative is set.")


if __name__ == "__main__":
    main()
