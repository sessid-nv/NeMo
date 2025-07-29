# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
import torch.distributed as dist
from lightning import LightningModule
from omegaconf import DictConfig, OmegaConf
from peft import PeftModel
from torch import Tensor
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    loss_parallel,
    parallelize_module,
)
from transformers import DynamicCache

from nemo.collections.audio.parts.utils.resampling import resample
from nemo.collections.common.tokenizers import AutoTokenizer
from nemo.collections.speechlm2.data.utils import get_pad_id, deduplicate_results
from nemo.collections.speechlm2.models.duplex_s2s_model import replace_control_speech_codes, tokens_to_str
from nemo.collections.speechlm2.modules import TransformerARSpeechDecoder
from nemo.collections.speechlm2.parts.hf_hub import HFHubMixin
from nemo.collections.speechlm2.parts.lora import maybe_install_lora
from nemo.collections.speechlm2.parts.metrics.asr_bleu import ASRBLEU
from nemo.collections.speechlm2.parts.metrics.bleu import BLEU
# from nemo.collections.speechlm2.parts.metrics.mos import MOS
from nemo.collections.speechlm2.parts.optim_setup import configure_optimizers, is_frozen
from nemo.collections.speechlm2.parts.precision import fp32_precision
from nemo.collections.speechlm2.parts.pretrained import load_pretrained_hf, setup_audio_codec, setup_speech_encoder
from nemo.core.neural_types import AudioSignal, LabelsType, LengthsType, NeuralType
from nemo.utils import logging
import os
import torchaudio
import json
from collections import defaultdict
from torch.nn.utils.rnn import pad_sequence

class DuplexS2SSpeechDecoderModel(LightningModule, HFHubMixin):
    def __init__(self, cfg: dict) -> None:
        assert isinstance(cfg, dict), (
            "You must pass the config to DuplexS2SModel as a Python dict to support hyperparameter serialization "
            f"in PTL checkpoints (we got: '{type(cfg)=}')."
        )
        super().__init__()
        self.save_hyperparameters()
        self.cfg = DictConfig(cfg)

        setup_audio_codec(self)
        self._codebook_size = self.audio_codec.vector_quantizer.codebook_size_per_group
        self._num_codebooks = self.audio_codec.vector_quantizer.num_groups

        # We load the pretrained HF LLM using "ForCausalLM" variant so that we can obtain the
        # pretrained LM head weights.
        # However, for S2S we need to access the activations before LM head directly
        # to feed them to the audio codec head.
        self.tokenizer = AutoTokenizer(self.cfg.pretrained_llm, use_fast=True)
        llm = load_pretrained_hf(self.cfg.pretrained_llm, pretrained_weights=self.cfg.pretrained_weights).train()
        self.llm = llm.model  # fetch PretrainedBaseModel from model "ForCausalLM"
        self.lm_head = llm.lm_head
        # Note: we have to "move out" the token embedding outside of LLM to avoid
        #       messing up FSDP/TP hooks.
        self.embed_tokens = self.llm.embed_tokens
        del self.llm.embed_tokens
        maybe_install_lora(self)

        # Load the pretrained streaming ASR model and copy its parameters into the audio perception module.
        setup_speech_encoder(self)

        self.speech_generation = TransformerARSpeechDecoder(
            speech_decoder_parms=OmegaConf.to_container(self.cfg.speech_decoder),
            lantent_dim=self.llm.config.hidden_size,
            num_audio_codebooks=self._num_codebooks,
            num_audio_tokens_per_codebook=self.speech_vocab_size,
        )

        self.embed_audio_tokens = torch.nn.ModuleList(
            [
                torch.nn.Embedding(self.speech_vocab_size, self.embed_tokens.embedding_dim)
                for _ in range(self._num_codebooks)
            ]
        )
        self.audio_head = torch.nn.Linear(self.llm.config.hidden_size, self.speech_vocab_size * self._num_codebooks)

        # cached for quicker audio decoding
        self.register_buffer(
            "_control_codes",
            torch.tensor([self.speech_bos_id, self.speech_eos_id, self.speech_delay_id], device=self.device),
        )

        self._use_fsdp = self.cfg.get("use_fsdp", False)
        self._use_tp = False
        # Storage for collecting validation results across GPUs
        self.validation_results = defaultdict(list)
        self.use_silence_tokens = self.cfg.get("use_silence_tokens", False)
        if self.use_silence_tokens:
            self.silence_tokens = self.generate_silence_tokens(16000, self._num_codebooks)
            logging.info("Silence tokens enabled.")
        else:
            logging.info("Silence tokens disabled. Using speech_nosil_id for silence positions.")
        #self.silence_tokens = self.generate_silence_tokens(16000, self._num_codebooks)

    @property
    def speech_vocab_size(self):
        """Return the size of the audio codec codebook including extra speech BOS and EOS tokens."""
        return self._codebook_size + 3

    @property
    def speech_bos_id(self) -> int:
        """Indicates start of utterance generation (not start of inference!)."""
        return self._codebook_size

    @property
    def speech_eos_id(self) -> int:
        """Indicates end of utterance generation."""
        return self._codebook_size + 1

    @property
    def speech_delay_id(self) -> int:
        """Indicates start of inference (the very first frame)."""
        return self._codebook_size + 2

    @property
    def speech_nosil_id(self) -> int:
        """Indicates speech when there is function calling in the text channel."""
        return self.speech_eos_id

    @property
    def text_vocab_size(self):
        """Return the size of the text tokenizer."""
        return self.tokenizer.vocab_size

    @property
    def text_bos_id(self) -> int:
        return self.tokenizer.bos_id

    @property
    def text_eos_id(self) -> int:
        return self.tokenizer.eos_id

    @property
    def text_pad_id(self) -> int:
        """
        Text pad ID is used as a 'blank' for frames when the model is not speaking
        and for frames where the model is speaking but has already predicted the
        entire text channel's content.

        Example:

            flow:         |---user---||-------assistant--------||-user-|
            text channel:  0000000000  1xxxxxxx0000000000000002  000000

        Where 0 indicates PAD ID, 1 indicates BOS ID, 2 indacates EOS ID,
        and x indicates tokens corresponding to actual text

        """
        return get_pad_id(self.tokenizer)

    def cal_token_acc(self, pad_outputs, pad_targets, ignore_label):
        pad_pred = pad_outputs.argmax(-1)
        mask = pad_targets != ignore_label
        numerator = torch.sum(
            pad_pred.masked_select(mask) == pad_targets.masked_select(mask))
        denominator = torch.sum(mask)
        return (numerator / denominator).detach().item()

    def forward(self, input_embeds: Tensor, cache=None, input_audio_tokens=None, text_label=None, loss_mask=None) -> dict[str, Tensor]:
        """
        Separated text and speech prediction:
            - Speech prediction is achieved by a independent AR decoder based on last_hidden_state + audio tokens
            - For KV-cache:
                (1) llm cache depends on input cache is None or Not
                (2) speech_generation cache relys on reset_input_and_kv_cache function.
        """

        out = self.llm(
            inputs_embeds=input_embeds, past_key_values=cache, use_cache=cache is not None, return_dict=True
        )
        B, T = input_embeds.shape[:2]
        text_logits = self.lm_head(out['last_hidden_state'])  # (B, T, text_vocab_size)

        if loss_mask is not None:
            # This is training Mode
            loss_mask = loss_mask[:, :, -1].reshape(loss_mask.size(0), loss_mask.size(1))
            self.speech_generation.reset_input_and_kv_cache(use_cache=False)
            text_emb = self.embed_tokens(text_label)

        else:
            # This is infernece mode
            text_emb = self.embed_tokens(text_logits[:, -1].argmax(dim=-1).unsqueeze(dim=1))


        speech_generation_input = out['last_hidden_state'] + self.cfg.get("text_embedding_weight", 0.0) * text_emb
        _, audio_logits = self.speech_generation(
            speech_generation_input.transpose(0, 1), loss_mask, input_audio_tokens=input_audio_tokens
        )

        audio_logits = audio_logits.view(B, T, self._num_codebooks, self.speech_vocab_size)

        ans = {
            "text_logits": text_logits,
            "audio_logits": audio_logits,
        }
        if cache is not None:
            ans["cache"] = out["past_key_values"]
        return ans

    def prepare_inputs(self, batch: dict):
        """
        Similar to DuplexS2SModel.prepare_inputs, with following changes:
            (1) Add 'input_audio_tokens' and 'loss_mask' in return value for TransformerARSpeechDecoder
            (2) Remove audio codec embedding from 'input_embeds'
        """
        
        source_encoded, source_encoded_lens = self.perception(
            input_signal=batch["source_audio"], input_signal_length=batch["source_audio_lens"]
        )

        target_tokens = batch["target_tokens"]
        if (diff := target_tokens.shape[1] - source_encoded.shape[1]) < 0:
            target_tokens = torch.cat(
                [
                    target_tokens,
                    (
                        torch.ones(source_encoded.shape[0], abs(diff), device=source_encoded.device) * self.text_pad_id
                    ).to(torch.long),
                ],
                dim=-1,
            )
        elif diff > 0:
            target_tokens = target_tokens[:, : source_encoded.shape[1]]

        with fp32_precision(), torch.no_grad():
            target_codes, target_codes_lens = self.audio_codec.encode(
                audio=batch["target_audio"], audio_len=batch["target_audio_lens"]
            )
        target_codes = target_codes.transpose(1, 2)  # (B, K, T) -> (B, T, K)

        if (tl := target_codes.shape[1]) != (sl := source_encoded.shape[1]):
            if tl < sl:
                diff = sl - tl
                source_encoded = source_encoded[:, :tl]
                target_tokens = target_tokens[:, :tl]
                torch.clamp_(source_encoded_lens, max=tl)
            else:
                diff = tl - sl
                target_codes = target_codes[:, :sl]
                torch.clamp_(target_codes_lens, max=sl)
            if diff > 2:
                logging.warning(
                    f"A mismatch between source ({sl}) and target ({tl}) sequence length greater than 2 detected. "
                    f"This may indicate significant desynchronization in longer sessions."
                )

        btt = target_tokens[..., None]
        target_codes = torch.where(btt == self.text_bos_id, self.speech_bos_id, target_codes)
        target_codes = torch.where(btt == self.text_eos_id, self.speech_eos_id, target_codes)
        target_codes = torch.cat(
            [
                torch.full(
                    [target_codes.shape[0], 1, target_codes.shape[-1]],
                    fill_value=self.speech_delay_id,
                    device=self.device,
                    dtype=torch.long,
                ),
                target_codes[:, :-1],
            ],
            dim=1,
        )

        input_ids = torch.cat([target_codes, target_tokens[..., None]], dim=-1)
        if self._use_tp:
            tp_world_size = self.device_mesh["tensor_parallel"].size()
            if (remainder := (input_ids.shape[1] - 1) % tp_world_size) != 0:
                input_ids = input_ids[:, :-remainder]
                source_encoded = source_encoded[:, :-remainder]

        text_inputs = input_ids[:, :-1, -1]  # (B, T-1)
        text_labels = input_ids[:, 1:, -1]  # (B, T-1)
        audio_inputs = input_ids[:, :-1, :-1]  # (B, T-1, K)
        audio_labels = input_ids[:, 1:, :-1]  # (B, T-1, K)

        input_embeds = self.embed_tokens(text_inputs)

        input_embeds.add_(source_encoded[:, :-1] * self.cfg.get("duplex_user_channel_weight", 1.0))

        loss_mask = torch.ones_like(
            torch.cat([text_labels.unsqueeze(-1), audio_labels], dim=-1),
            device=self.device,
            dtype=torch.bool,
        )

        return {
            "input_embeds": input_embeds,
            "input_lens": source_encoded_lens - 1,
            "output_lens": target_codes_lens - 1,
            "text_labels": text_labels,
            "input_audio_tokens": audio_inputs,
            "audio_labels": audio_labels,
            "loss_mask": loss_mask,
        }

    def training_step(self, batch: dict, batch_idx: int):
        for m in (self.perception.preprocessor, self.perception.encoder, self.llm, self.speech_generation):
            if is_frozen(m):
                m.eval()
        
        if 'call_responses' in batch and 'instructions' in batch and batch['instructions'] is not None: # add function calling channel
            inputs = self.prepare_inputs_fc(batch)
        else:
            inputs = self.prepare_inputs(batch)
            
        forward_outputs = self(
            inputs["input_embeds"],
            input_audio_tokens=inputs["input_audio_tokens"],
            text_label=inputs['text_labels'],
            loss_mask=inputs["loss_mask"],
        )
        num_frames = inputs["input_lens"].sum()
        with loss_parallel():
            text_loss = (
                torch.nn.functional.cross_entropy(
                    forward_outputs["text_logits"].flatten(0, 1),  # (B, T, Vt) -> (*, Vt)
                    inputs["text_labels"].flatten(0, 1),
                    reduction="sum",
                )
                / num_frames
            )
            audio_loss = torch.nn.functional.cross_entropy(
                forward_outputs["audio_logits"].flatten(0, 2),  # (B, T, K, Vs) -> (*, Vs)
                inputs["audio_labels"].flatten(0, 2),
                reduction="sum",
            ) / (num_frames * self._num_codebooks)
        loss = self.cfg.text_loss_weight * text_loss + self.cfg.audio_loss_weight * audio_loss

        # text_acc = self.cal_token_acc(forward_outputs["text_logits"].flatten(0, 1), inputs["text_labels"].flatten(0, 1), 0 )
        # audio_acc = self.cal_token_acc(forward_outputs["audio_logits"].flatten(0, 1), inputs["audio_labels"].flatten(0, 1), -1)

        B, T = inputs["input_embeds"].shape[:2]
        ans = {
            "loss": loss,
            "learning_rate": (
                torch.as_tensor(self.trainer.optimizers[0].param_groups[0]['lr'] if self._trainer is not None else 0)
            ),
            "text_loss": text_loss,
            "audio_loss": audio_loss,
            "batch_size": B,
            "sequence_length": T,
            "num_frames": num_frames.to(torch.float32),  # avoid warning
            "padding_ratio": num_frames / (B * T),
        }
        self.log_dict(ans, on_step=True)
        return ans

    def on_train_epoch_start(self) -> None:
        setup_audio_codec(self)  # potentially reloads the audio codec to make sure it's in fp32

    def on_validation_epoch_start(self) -> None:
        self.on_train_epoch_start()
        self.asr_bleu = ASRBLEU(self.cfg.scoring_asr).reset()
        self.bleu = BLEU().reset()
        # This mos evaluation is relied on UTMOSv2,
        # it is not very accurate since generated audio contains long silence segments.
        # self.mos = MOS().reset()
    
    def save_validation_results_as_json(self, prefix="val"):
        """
        Save validation results as JSON files, gathering from all GPUs but writing only from GPU 0.
              
        Files are saved in JSONL format (one JSON object per line) in the following structure:
        - {prefix}_all_results.jsonl: All results combined
        - {prefix}_{dataset_name}_results.jsonl: Results per dataset
        
        Args:
            prefix (str): Prefix for the output files (default: "val" for validation, "test" for testing)
        """
        if not self.validation_results:
            return
            
        # Gather results from all GPUs
        all_results = {}
        for name, results in self.validation_results.items():
            # Convert results to a format that can be gathered
            if dist.is_initialized():
                gathered_results = [None] * dist.get_world_size()
                dist.all_gather_object(gathered_results, results)
                
                # Combine results from all GPUs
                combined_results = []
                for gpu_results in gathered_results:
                    if gpu_results is not None:
                        combined_results.extend(gpu_results)
            else:
                # Single GPU case
                combined_results = results
            
            all_results[name] = combined_results
        
        # Save JSON files only from GPU 0
        if not dist.is_initialized() or dist.get_rank() == 0:
            save_dir = self.cfg.get("json_save_path", None)
            if save_dir is None:
                save_dir = os.path.join(self.trainer.log_dir, f"{prefix}_results")
            
            os.makedirs(save_dir, exist_ok=True)
            
            # Deduplicate results before saving
            # Lhotse can produce duplicate samples during distributed inference (see:
            # https://github.com/lhotse-speech/lhotse/blob/fda1a986e5e1e72a14c82049b4ee709fc09a81e6/lhotse/dataset/sampling/base.py#L349)
            # We remove duplicates where the prefix before '_dup' exists in the dataset
            for name, results in all_results.items():
                all_results[name] = deduplicate_results(results)
            
            # Save combined results
            combined_file = os.path.join(save_dir, f"{prefix}_all_results.jsonl")
            with open(combined_file, 'w', encoding='utf-8') as f:
                for name, results in all_results.items():
                    for result in results:
                        f.write(json.dumps(result, ensure_ascii=False) + '\n')
            
            # Save per-dataset results
            for name, results in all_results.items():
                dataset_file = os.path.join(save_dir, f"{prefix}_{name}_results.jsonl")
                with open(dataset_file, 'w', encoding='utf-8') as f:
                    for result in results:
                        f.write(json.dumps(result, ensure_ascii=False) + '\n')
            
            logging.info(f"Validation results saved to {save_dir}")
        
        # Clear the results for next epoch
        self.validation_results.clear()

    def on_validation_epoch_end(self, prefix="val") -> None:
        asr_bleu = self.asr_bleu.compute()
        for k, m in asr_bleu.items():
            self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
        bleu = self.bleu.compute()
        for k, m in bleu.items():
            self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
        # mos = self.mos.compute()
        # for k, m in mos.items():
        #     self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
        # Save validation results as JSON
        self.save_validation_results_as_json(prefix=prefix)

    def transcribe_audio(self, audio, audio_lens):
        if audio_lens is None:
            audio_lens = [audio.shape[1]] * audio.shape[0]
        
        hyps = self.asr_bleu.asr.transcribe(
            [aud[:alen] for aud, alen in zip(audio, audio_lens)],
            batch_size=audio.shape[0],
            verbose=False,
        )
        hyps = [hyp.text for hyp in hyps]
        return hyps

    def validation_step(self, batch: dict, batch_idx: int):    
        for name, dataset_batch in batch.items():
            
            if dataset_batch is None:
                continue  # some dataset is exhausted

            metadata = dataset_batch.get('metadata', [{}] * len(dataset_batch['target_texts']))
            if 'instructions' in dataset_batch and dataset_batch['instructions'] is not None:
                results = self.offline_inference_fc(
                    dataset_batch["source_audio"],
                    dataset_batch["source_audio_lens"],
                    dataset_batch["instructions"],
                    dataset_batch["instructions_len"],
                )
            else:
                results = self.offline_inference(
                    dataset_batch["source_audio"],
                    dataset_batch["source_audio_lens"],
                )


            with fp32_precision():
                pred_audios = resample(results["audio"], 22050, 16000)


            if self.cfg.get('audio_save_path') is not None:
                self.save_predicted_audio_stereo(pred_audios, dataset_batch, name)

            # self.mos.update(
            #     name=name,
            #     pred_audios=pred_audios,
            #     tmp_dir=os.path.join(self.cfg.get('audio_save_path'), "tmp"),
            # )
                        # Get ASR hypotheses for the generated audio
            with fp32_precision():  # torchaudio resample is fragile to bfloat16 default dtype as well
              
                asr_hyps = self.transcribe_audio(results["audio"], results["audio_len"])
                target_audio_hyps = self.transcribe_audio(dataset_batch["target_audio"], dataset_batch["target_audio_lens"])

            # Collect results for JSON saving
            for i in range(len(dataset_batch["target_texts"])):
                result_entry = {
                    "text": dataset_batch["target_texts"][i],
                    "pred_text": results["text"][i],
                    "speech_preds_transcribed": asr_hyps[i],
                    "speech_answers_transcribed": target_audio_hyps[i],
                    "sample_id": dataset_batch["sample_id"][i] if "sample_id" in dataset_batch else i,
                    "dataset_name": name,
                    "audio_filepath": metadata[i]['audio_filepath']
                }
                if 'instructions' in dataset_batch and dataset_batch['instructions'] is not None:
                    result_entry['sys_prompt'] = dataset_batch['instructions_raw_text'][i]
                    result_entry['call_response'] = dataset_batch['call_responses_raw_text'][i]
                self.validation_results[name].append(result_entry)

            self.asr_bleu.update_v2(
                name=name,
                refs=dataset_batch["target_texts"],
                pred_audio=pred_audios,
                pred_audio_lens=(results["audio_len"] / 22050 * 16000).to(torch.long),
                asr_hyps=asr_hyps
            )

            self.bleu.update(name=name, refs=dataset_batch["target_texts"], hyps=results["text"])

    def save_predicted_audio_stereo(self, pred_audios, dataset_batch, name):

        save_path = os.path.join(self.cfg.get('audio_save_path'), name)
        os.makedirs(save_path, exist_ok=True)

        for i in range(len(pred_audios)):

            pred_audio = pred_audios[i]
            user_audio = dataset_batch["source_audio"][i]
            target_audio = dataset_batch["target_audio"][i]

            T1 = pred_audio.shape[0]
            T2 = user_audio.shape[0]
            T3 = target_audio.shape[0]
            max_len = max(T1, T2, T3)

            pred_audio_padded = torch.nn.functional.pad(pred_audio, (0, max_len - T1), mode='constant', value=0)
            user_audio_padded = torch.nn.functional.pad(user_audio, (0, max_len - T2), mode='constant', value=0)
            target_audio_padded = torch.nn.functional.pad(target_audio, (0, max_len - T3), mode='constant', value=0)
            stereo_audio = torch.stack([user_audio_padded, pred_audio_padded], dim=0)

            sample_id = dataset_batch['sample_id'][i]
            if not sample_id:
                sample_id = dataset_batch['target_texts'][i][:15].replace(" ", "_")

            save_filename = os.path.join(save_path, f"{sample_id}.wav")
            save_filename_user = os.path.join(save_path, f"{sample_id}_user.wav")
            save_filename_pred = os.path.join(save_path, f"{sample_id}_pred.wav")
            save_filename_target = os.path.join(save_path, f"{sample_id}_target.wav")
            torchaudio.save(
                save_filename,
                stereo_audio.float().cpu(),
                16000
            )
            
            torchaudio.save(
                save_filename_user,
                user_audio_padded.unsqueeze(0).float().cpu(),
                16000
            )
            torchaudio.save(
                save_filename_pred,
                pred_audio_padded.unsqueeze(0).float().cpu(),
                16000
            )
            torchaudio.save(
                save_filename_target,
                target_audio_padded.unsqueeze(0).float().cpu(),
                16000
            )



    def on_test_epoch_start(self) -> None:
        return self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        return self.on_validation_epoch_end(prefix="test")

    def test_step(self, *args, **kwargs):
        return self.validation_step(*args, **kwargs)

    def _get_bos_embedding(self) -> torch.Tensor:
        """
        Remove the audio codec embedding for the beginning of AR decoding.
        """
        text_bos = torch.full((1,), fill_value=self.text_pad_id, device=self.device)
        input_embeds = self.embed_tokens(text_bos)
        return input_embeds

    @torch.no_grad()
    def offline_inference(
        self,
        input_signal: torch.Tensor,
        input_signal_lens: torch.Tensor,
        decode_audio: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Autoregressive prediction.

        Args:
            input_signal: a batch of waveforms with shape (B, T) with source sampling rate.
            input_signal_lens: example lengths as number of samples of shape (B,).
            decode_audio: bool, whether to decode audio codes to waveform.

        Returns:
            A dict with keys:
                * "text": generated text, de-tokenized to strings, properly skipping text_pad_id; list of length B.
                * "tokens_text": generated text tokens of shape (B, T2).
                * "tokens_audio": generated audio codes of shape (B, T2, K) where `K=num_codebooks`.
                * "tokens_len" output lengths as number of tokens of shape (B,).
                * "audio": generated waveform of shape (B, T3) (`decode_audio=True`).
                * "audio_len" output lengths as number of waveform samples of shape (B,) (when `decode_audio=True`).
        """
        
        if input_signal.shape[1] > 22050 * 200:
            input_signal = input_signal[:, :22050 * 200]
            input_signal_lens = torch.clamp(input_signal_lens, max=22050 * 200)

        input_embeds, lengths = self.perception(
            input_signal=input_signal,
            input_signal_length=input_signal_lens,
        )
        B, T_local, H = input_embeds.shape

        # Determine decoding length and pad if FSDP
        if self._use_fsdp:
            T_tensor = torch.tensor([T_local], device=input_embeds.device)
            dist.all_reduce(T_tensor, op=dist.ReduceOp.MAX)
            T = int(T_tensor.item())
            if T > T_local:
                last_frame = input_embeds[:, T_local - 1 : T_local, :]  # (B,1,H)
                pad = last_frame.repeat(1, T - T_local, 1)  # (B, T-T_local, H)
                input_embeds = torch.cat([input_embeds, pad], dim=1)
        else:
            T = T_local

        # Apply channel weight
        input_embeds *= self.cfg.get("duplex_user_channel_weight", 1.0)

        # This cache is for self.llm
        cache = DynamicCache()
        # Call reset_input_and_kv_cache to enable cache for TransformerARSpeechDecoder
        self.speech_generation.reset_input_and_kv_cache(use_cache=True)
        gen_text = torch.empty(B, T, device=self.device, dtype=torch.long)
        gen_audio = torch.empty(B, T, self._num_codebooks, device=self.device, dtype=torch.long)

        # First step, use speech_delay token
        input_embeds[:, 0] += self._get_bos_embedding()
        first_audio = torch.full(
            [B, 1, self._num_codebooks],
            fill_value=self.speech_delay_id,
            device=self.device,
            dtype=torch.long,
        )
        ans = self(input_embeds[:, :1], cache=cache, input_audio_tokens=first_audio, loss_mask=None)
        gen_text[:, 0] = ans["text_logits"][:, -1].argmax(dim=-1)
        gen_audio[:, 0] = ans["audio_logits"][:, -1].argmax(dim=-1)

        # Autoregressive loop
        for t in range(1, T):
            last_emb = self.embed_tokens(gen_text[:, t - 1])
            input_embeds[:, t] += last_emb
            current_audio = gen_audio[:, t - 1 : t, :]
            ans = self(input_embeds[:, t : t + 1], cache=ans["cache"], input_audio_tokens=current_audio)
            gen_text[:, t] = ans["text_logits"][:, -1].argmax(dim=-1)
            gen_audio[:, t] = ans["audio_logits"][:, -1].argmax(dim=-1)

        # Trim back to local length if padded
        if self._use_fsdp and T > T_local:
            gen_text = gen_text[:, :T_local]
            gen_audio = gen_audio[:, :T_local]

        ans = {
            "text": tokens_to_str(gen_text, lengths, tokenizer=self.tokenizer, pad_id=self.text_pad_id),
            "tokens_text": gen_text,
            "tokens_audio": gen_audio,
            "tokens_len": lengths,
        }

        if decode_audio:
            gen_audio_codes = replace_control_speech_codes(gen_audio, self._control_codes)
            with fp32_precision(), torch.no_grad():
                predicted_audio, predicted_audio_lens = self.audio_codec.decode(
                    tokens=gen_audio_codes.transpose(1, 2), tokens_len=lengths
                )
            ans["audio"] = predicted_audio
            ans["audio_len"] = predicted_audio_lens

        return ans

    def backward(self, *args, **kwargs):
        with loss_parallel():
            super().backward(*args, **kwargs)

    def configure_optimizers(self):
        return configure_optimizers(self)

    @property
    def oomptimizer_schema(self) -> dict:
        """
        Return a typing schema for optimal batch size calibration for various
        sequence lengths using OOMptimizer.
        """
        return {
            "cls": dict,
            "inputs": [
                {"name": "source_audio", "type": NeuralType(("B", "T"), AudioSignal()), "seq_length": "input"},
                {"name": "source_audio_lens", "type": NeuralType(("B",), LengthsType()), "seq_length": "input"},
                {"name": "target_audio", "type": NeuralType(("B", "T"), AudioSignal()), "seq_length": "input"},
                {"name": "target_audio_lens", "type": NeuralType(("B",), LengthsType()), "seq_length": "input"},
                {
                    "name": "target_tokens",
                    "type": NeuralType(("B", "T"), LabelsType()),
                    "seq_length": "output",
                    "vocab_size": self.tokenizer.vocab_size,
                },
            ],
        }

    def configure_model(self) -> None:
        # TODO(pzelasko): refactor into separate module re-usable across models
        device_mesh = self.device_mesh
        if device_mesh is None:
            return

        llm = self.llm
        if isinstance(llm, PeftModel):
            llm = llm.base_model.model

        if (tp_mesh := device_mesh["tensor_parallel"]).size() > 1:
            self._use_tp = True

            plan = {
                "layers.0": PrepareModuleInput(
                    input_layouts=(Replicate(),),  # , None)
                    desired_input_layouts=(Shard(1),),  # , None)
                    use_local_output=True,
                ),
                "norm": SequenceParallel(),
            }
            parallelize_module(llm, tp_mesh, plan)

            for transformer_block in llm.layers:
                plan = {
                    "input_layernorm": SequenceParallel(),
                    "self_attn.q_proj": ColwiseParallel(),
                    "self_attn.k_proj": ColwiseParallel(),
                    "self_attn.v_proj": ColwiseParallel(),
                    "self_attn.o_proj": RowwiseParallel(output_layouts=Shard(1)),
                    "post_attention_layernorm": SequenceParallel(),
                    "mlp": PrepareModuleInput(
                        input_layouts=(Shard(1),),
                        desired_input_layouts=(Replicate(),),
                    ),
                    "mlp.gate_proj": ColwiseParallel(),
                    "mlp.up_proj": ColwiseParallel(),
                    "mlp.down_proj": RowwiseParallel(output_layouts=Shard(1)),
                    # "pre_feedforward_layernorm": SequenceParallel(),
                    # "post_feedforward_layernorm": SequenceParallel(),
                }

                # Adjust attention module to use the local number of heads
                attn_layer = transformer_block.self_attn
                for attr in ("num_heads", "num_key_value_heads", "hidden_size"):
                    val = getattr(attn_layer, attr)
                    if val % tp_mesh.size() != 0:
                        logging.warning(
                            f"attn_layer.{attr}={val} is not divisible by {tp_mesh.size()=}: "
                            f"set a different tensor parallelism size to avoid errors."
                        )
                    setattr(attn_layer, attr, val // tp_mesh.size())

                parallelize_module(transformer_block, tp_mesh, plan)

            for m in (self.lm_head, self.audio_head):
                parallelize_module(
                    m,
                    tp_mesh,
                    ColwiseParallel(
                        input_layouts=Shard(1),
                        output_layouts=Shard(-1),
                        use_local_output=False,
                    ),
                )

        if (dp_mesh := device_mesh["data_parallel"]).size() > 1:
            assert dp_mesh.ndim == 1
            self._use_fsdp = True

            fsdp_config = {"mesh": dp_mesh}

            for idx, layer in enumerate(llm.layers):
                llm.layers[idx] = fully_shard(layer, **fsdp_config)
            self.embed_tokens = fully_shard(self.embed_tokens, **fsdp_config)
            self.llm = fully_shard(self.llm, **fsdp_config)
            self.lm_head = fully_shard(self.lm_head, **fsdp_config)
            self.perception = fully_shard(self.perception, **fsdp_config)
            self.speech_generation = fully_shard(self.speech_generation, **fsdp_config)

    def generate_silence_tokens(self, time_steps: int, num_codebooks: int) -> torch.Tensor:
            """
            Generate silence tokens with the given time steps and number of codebooks.
            
            Args:
                time_steps (int): Number of time steps (rows) in the output tensor
                num_codebooks (int): Number of codebooks (columns) in the output tensor
                
            Returns:
                torch.Tensor: Tensor of shape (time_steps, num_codebooks) containing silence tokens
            """
            # generate silence tokens
            with torch.no_grad():
                silence_tokens , silence_tokens_lens = self.audio_codec.encode(audio = torch.zeros(1,16000,dtype=self.audio_codec.dtype,device=self.audio_codec.device),audio_len = torch.tensor([16000], device=self.audio_codec.device))
                unique_values = silence_tokens[0, :, 0]
            
            return unique_values

    def create_silence_encoded(self, codes: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            with fp32_precision(), torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16
                ):
                codes_len = torch.tensor([codes.shape[0]], device=codes.device)
                audio, audio_lens = self.audio_codec.decode(
                            tokens = codes.unsqueeze(0).transpose(1, 2), 
                            tokens_len = codes_len
                        ) 
                audio = resample(audio, 22050, 16000)
                audio_lens = torch.tensor([audio.shape[1]], device=audio.device)
                encoded,encoded_lens = self.perception(
                    input_signal=audio, input_signal_length=audio_lens
                )
                encoded = encoded.squeeze(0)
                
                # Ensure encoded shape[0] matches codes.shape[0]
                codes_length = codes.shape[0]
                encoded_length = encoded.shape[0]
                
                if encoded_length > codes_length:
                    # Cut the difference from the end
                    encoded = encoded[:codes_length]
                elif encoded_length < codes_length:
                    # Repeat the last column to match the codes length
                    diff = codes_length - encoded_length
                    last_column = encoded[-1:].repeat(diff, 1)
                    encoded = torch.cat([encoded, last_column], dim=0)
        
        return encoded

    def convert_to_silence_tokens(self, speech_nosil_tokens):
        """
        Convert speech_nosil_id tokens to actual silence tokens through decode-encode process.
        
        Args:
            speech_nosil_tokens: Tensor of shape [time_steps, num_codebooks] with speech_nosil_id values
            
            
        Returns:
            silence_tokens: Tensor of shape [time_steps, num_codebooks] with actual silence tokens
        """
        
        
        # Decode tokens to speech
        with torch.no_grad():
            with fp32_precision(), torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16
                ):

                speech_nosil_tokens_lengths = torch.tensor([speech_nosil_tokens.shape[0]], device=speech_nosil_tokens.device)

                audio, audio_lens = self.audio_codec.decode(
                    tokens = speech_nosil_tokens.unsqueeze(0).transpose(1, 2), 
                    tokens_len = speech_nosil_tokens_lengths
                ) 
                
                pure_silence = torch.full_like(audio, fill_value=0.0)
                pure_silence_lengths = torch.tensor([pure_silence.shape[1]], device=pure_silence.device)               
                silence_tokens , silence_tokens_lens = self.audio_codec.encode(
                    audio = pure_silence,
                    audio_len = pure_silence_lengths
                )
                
                            
                silence_tokens = silence_tokens.transpose(1, 2).squeeze(0)
                pure_silence_1 = torch.zeros(1,16000,device=pure_silence.device)
                pure_silence_1_lengths = torch.tensor([pure_silence_1.shape[1]], device=pure_silence.device)
                silence_tokens_1 , silence_tokens_lens_1 = self.audio_codec.encode(
                    audio = pure_silence_1,
                    audio_len = pure_silence_1_lengths
                )
                unique_values = silence_tokens_1[0, :, 0]
                silence_tokens_repeated = unique_values.repeat(n, 1)
                # Ensure the length matches speech_nosil_tokens_lengths
                if silence_tokens.shape[0] > speech_nosil_tokens_lengths[0]:
                    # Truncate if too long
                    silence_tokens = silence_tokens[:speech_nosil_tokens_lengths[0]]
                if silence_tokens.shape[0] < speech_nosil_tokens_lengths[0]:
                    padding_needed = speech_nosil_tokens_lengths[0] - silence_tokens.shape[0]  
                    
                    last_n_rows = silence_tokens[-padding_needed:]  

                    silence_tokens = torch.cat([silence_tokens, last_n_rows], dim=0)
                
                
                return silence_tokens

    def prepare_inputs_fc(self, batch: dict):
        """
        Similar to DuplexS2SModel.prepare_inputs, with following changes:
            (1) Add 'input_audio_tokens' and 'loss_mask' in return value for TransformerARSpeechDecoder
            (2) Remove audio codec embedding from 'input_embeds'
        """
        
        source_encoded, source_encoded_lens = self.perception(
            input_signal=batch["source_audio"], input_signal_length=batch["source_audio_lens"]
        )

        target_tokens = batch["target_tokens"]
        if (diff := target_tokens.shape[1] - source_encoded.shape[1]) < 0:
            target_tokens = torch.cat(
                [
                    target_tokens,
                    (
                        torch.ones(source_encoded.shape[0], abs(diff), device=source_encoded.device) * self.text_pad_id
                    ).to(torch.long),
                ],
                dim=-1,
            )
        elif diff > 0:
            target_tokens = target_tokens[:, : source_encoded.shape[1]]

        with fp32_precision(), torch.no_grad():
            target_codes, target_codes_lens = self.audio_codec.encode(
                audio=batch["target_audio"], audio_len=batch["target_audio_lens"]
            )
        target_codes = target_codes.transpose(1, 2)  # (B, K, T) -> (B, T, K)

        if (tl := target_codes.shape[1]) != (sl := source_encoded.shape[1]):
            if tl < sl:
                diff = sl - tl
                source_encoded = source_encoded[:, :tl]
                target_tokens = target_tokens[:, :tl]
                torch.clamp_(source_encoded_lens, max=tl)
            else:
                diff = tl - sl
                target_codes = target_codes[:, :sl]
                torch.clamp_(target_codes_lens, max=sl)
            if diff > 2:
                logging.warning(
                    f"A mismatch between source ({sl}) and target ({tl}) sequence length greater than 2 detected. "
                    f"This may indicate significant desynchronization in longer sessions."
                )

        btt = target_tokens[..., None]
        target_codes = torch.where(btt == self.text_bos_id, self.speech_bos_id, target_codes)
        target_codes = torch.where(btt == self.text_eos_id, self.speech_eos_id, target_codes)
        target_codes = torch.cat(
            [
                torch.full(
                    [target_codes.shape[0], 1, target_codes.shape[-1]],
                    fill_value=self.speech_delay_id,
                    device=self.device,
                    dtype=torch.long,
                ),
                target_codes[:, :-1],
            ],
            dim=1,
        )

        source_encoded_fc = []
        target_codes_fc = []
        target_tokens_fc = []
        # over batch dimension
        for i, target_code in enumerate(target_codes):
            target_token = target_tokens[i]
            encoded_user = source_encoded[i]
            
            if 'call_responses' in batch and 'instructions' in batch and batch['instructions'] is not None: # add function calling channel

                sys_prompts = batch['instructions'][i]
                sys_prompt_lens = batch['instructions_len'][i]
                sys_prompts = sys_prompts[:sys_prompt_lens] # ignore pad tokens
                call_responses = batch['call_responses'][i]
                call_response_lengths = batch['call_response_lengths'][i]
                call_response_steps =  batch['call_response_steps'][i]

                if call_responses.shape[-1] > sys_prompts.shape[-1]:
                    sys_prompt_pad = torch.full([(call_responses.shape[-1]-sys_prompts.shape[-1])], self.text_pad_id, device=sys_prompts.device)
                    sys_prompts_extended = torch.cat([sys_prompts, sys_prompt_pad])
                    call_responses_extened = call_responses
                elif call_responses.shape[-1] < sys_prompts.shape[-1]:
                    call_response_pad = torch.full([call_responses.shape[0], (sys_prompts.shape[-1]-call_responses.shape[-1])], self.text_pad_id, device=call_responses.device)
                    call_responses_extened = torch.cat([call_responses, call_response_pad], axis=1)
                    sys_prompts_extended = sys_prompts
                else:
                    sys_prompts_extended = sys_prompts
                    call_responses_extened = call_responses
                
                # call_response_steps indicates when each function call occurs. Since we prepend the system instruction,
                # we need to shift each call_response_step by adding the system instruction length to maintain correct timing
                #call_response_steps_updated = call_response_steps + len(sys_prompts_extended) # update steps with system instruction
                # update steps with system instruction if it is not -1 (pad tokens)

                # Filter out padding values (-1) and add offset, then convert to tensor
                valid_steps = call_response_steps[call_response_steps >= 0]
                call_response_steps_updated = valid_steps + len(sys_prompts_extended)
                call_response_steps_extended = torch.cat([torch.tensor([0]).to(self.device), call_response_steps_updated], axis=-1)
                
                call_responses_extended = torch.cat([sys_prompts_extended.unsqueeze(0), call_responses_extened], axis=0)
                
                call_response_lengths_extended = torch.cat([sys_prompt_lens.unsqueeze(0), call_response_lengths], axis=-1)
                n_steps = len(call_response_steps_extended)

                shift_length = 0
                for j in range(n_steps):
                    if call_response_steps_extended[j] >= 0:
                        shift_length = call_response_steps_extended[j]
                        if shift_length == 0:
                            target_token = torch.cat([call_responses_extended[j], target_token], axis=0)
                            encoded_user = torch.cat([torch.full([len(call_responses_extended[j]), encoded_user.shape[-1]], 0.0, device=encoded_user.device), encoded_user], axis=0)
                            if self.use_silence_tokens:
                                target_code= torch.cat([self.silence_tokens.repeat(len(call_responses_extended[j]), 1), target_code], axis=0)
                            else:
                                target_code= torch.cat([torch.full([len(call_responses_extended[j]), target_code.shape[-1]], self.speech_nosil_id, device=target_code.device), target_code], axis=0) 
                            #target_code = torch.cat([self.silence_tokens.repeat(len(call_responses_extended[j]), 1), target_code], axis=0)
                            #silence_codes_agent = self.silence_tokens.repeat(len(call_responses_extended[j]), 1) # option 3
                            #target_code = torch.cat([silence_codes_agent, target_code], axis=0)
                            #silence_encoded_user = self.create_silence_encoded(silence_codes_agent)
                            #encoded_user = torch.cat([silence_encoded_user, encoded_user], axis=0)
                            
                        else:
                            target_token = torch.cat([target_token[:shift_length], call_responses_extended[j], target_token[shift_length:]], axis=0)
                            encoded_user = torch.cat([encoded_user[:shift_length], torch.full([len(call_responses_extended[j]), encoded_user.shape[-1]], 0.0, device=encoded_user.device), encoded_user[shift_length:]], axis=0)
                            if self.use_silence_tokens:
                                target_code = torch.cat([target_code[:shift_length], self.silence_tokens.repeat(len(call_responses_extended[j]), 1), target_code[shift_length:]], axis=0)
                            else:
                                target_code = torch.cat([target_code[:shift_length], torch.full([len(call_responses_extended[j]), target_code.shape[-1]], self.speech_nosil_id, device=target_code.device), target_code[shift_length:]], axis=0)                            
                            #target_code = torch.cat([target_code[:shift_length], self.silence_tokens.repeat(len(call_responses_extended[j]), 1), target_code[shift_length:]], axis=0)
                            #silence_codes_agent = self.silence_tokens.repeat(len(call_responses_extended[j]), 1)
                            #silence_encoded_user = self.create_silence_encoded(silence_codes_agent)
                            #encoded_user = torch.cat([encoded_user[:shift_length], silence_encoded_user, encoded_user[shift_length:]], axis=0)

            elif 'instructions' in batch and batch['instructions'] is not None: # system instruction only data
                sys_prompts = batch['instructions'][i]
                sys_prompt_lens = batch['instructions_len'][i]
                sys_prompts = sys_prompts[:sys_prompt_lens] # ignore pad tokens
                sys_prompts_extended = sys_prompts
                
                target_token = torch.cat([sys_prompts_extended, target_token], axis=0)
                encoded_user = torch.cat([torch.full([len(sys_prompts_extended), encoded_user.shape[-1]], 0.0, device=encoded_user.device), encoded_user], axis=0)
                if self.use_silence_tokens:
                    target_code = torch.cat([self.silence_tokens.repeat(len(sys_prompts_extended), 1), target_code], axis=0)
                else:
                    target_code = torch.cat([torch.full([len(sys_prompts_extended), target_code.shape[-1]], self.speech_nosil_id, device=target_code.device), target_code], axis=0)

            target_codes_fc.append(target_code)
            target_tokens_fc.append(target_token)
            source_encoded_fc.append(encoded_user)
        
        # Pad sequences to the same length
        if 'instructions' in batch and batch['instructions'] is not None:       
            target_tokens_fc = pad_sequence(target_tokens_fc, batch_first=True, padding_value=self.text_pad_id)
            source_encoded_fc = pad_sequence(source_encoded_fc, batch_first=True, padding_value=0.0)
            
            # Handle target_codes_fc padding based on silence token preference
            # if self.use_silence_tokens:
            #     # Custom padding with silence tokens since pad_sequence expects scalar values
            #     max_len = max(code.shape[0] for code in target_codes_fc)
            #     padded_codes = []
            #     for code in target_codes_fc:
            #         if code.shape[0] < max_len:
            #             # Calculate how much padding is needed
            #             pad_length = max_len - code.shape[0]
            #             # Create silence token padding
            #             silence_padding = self.silence_tokens.repeat(pad_length, 1)
            #             # Concatenate original code with silence padding
            #             padded_code = torch.cat([code, silence_padding], dim=0)
            #             padded_codes.append(padded_code)
            #         else:
            #             padded_codes.append(code)
            #     target_codes_fc = torch.stack(padded_codes, dim=0)
            # else:
            # With both options speech_nosil_id or silence tokens, the padding value is the same
            target_codes_fc = pad_sequence(target_codes_fc, batch_first=True, padding_value=self.speech_nosil_id)
            
            input_ids = torch.cat([target_codes_fc, target_tokens_fc[..., None]], dim=-1)
        else:
            input_ids = torch.cat([target_codes, target_tokens[..., None]], dim=-1)

        if self._use_tp:
            tp_world_size = self.device_mesh["tensor_parallel"].size()
            if (remainder := (input_ids.shape[1] - 1) % tp_world_size) != 0:
                input_ids = input_ids[:, :-remainder]
                if 'instructions' in batch and batch['instructions'] is not None:
                    source_encoded_fc = source_encoded_fc[:, :-remainder]
                else:
                    source_encoded = source_encoded[:, :-remainder]

        text_inputs = input_ids[:, :-1, -1]  # (B, T-1)
        text_labels = input_ids[:, 1:, -1]  # (B, T-1)
        audio_inputs = input_ids[:, :-1, :-1]  # (B, T-1, K)
        audio_labels = input_ids[:, 1:, :-1]  # (B, T-1, K)

        input_embeds = self.embed_tokens(text_inputs)

        if 'instructions' in batch and batch['instructions'] is not None:
            input_embeds.add_(
                source_encoded_fc[:, :-1] * self.cfg.get("duplex_user_channel_weight", 1.0)
            )
        else:
            input_embeds.add_(
                source_encoded[:, :-1] * self.cfg.get("duplex_user_channel_weight", 1.0)
            )

        loss_mask = torch.ones_like(
            torch.cat([text_labels.unsqueeze(-1), audio_labels], dim=-1),
            device=self.device,
            dtype=torch.bool,
        )

        # [TODO] Recheck the loss mask since the base code does not include it.
        # if self.cfg.get("mask_sequence_loss", True):
        #     # set the mask based on the target_token_lens to disconsider sequence padding in loss
        #     for i in range(batch["target_token_lens"].size(0)):
        #         speech_end_idx = batch["target_token_lens"][i]
        #         loss_mask[i, speech_end_idx:, :] = 0

        #     # check new mask consistency
        #     mask_lengths = loss_mask[:, :, 0].sum(-1)
        #     assert torch.allclose(
        #         batch["target_token_lens"].float(), mask_lengths.float(), atol=2.0
        #     )

        return {
            "input_embeds": input_embeds,
            "input_lens": source_encoded_lens - 1,
            "output_lens": target_codes_lens - 1,
            "text_labels": text_labels,
            "input_audio_tokens": audio_inputs,
            "audio_labels": audio_labels,
            "loss_mask": loss_mask,
        }

    @torch.no_grad()
    def offline_inference_fc(
        self,
        input_signal: torch.Tensor,
        input_signal_lens: torch.Tensor,
        sys_prompts: torch.Tensor,
        sys_prompt_lens: torch.Tensor,
        decode_audio: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Autoregressive prediction.

        Args:
            input_signal: a batch of waveforms with shape (B, T) with source sampling rate.
            input_signal_lens: example lengths as number of samples of shape (B,).
            decode_audio: bool, whether to decode audio codes to waveform.

        Returns:
            A dict with keys:
                * "text": generated text, de-tokenized to strings, properly skipping text_pad_id; list of length B.
                * "tokens_text": generated text tokens of shape (B, T2).
                * "tokens_audio": generated audio codes of shape (B, T2, K) where `K=num_codebooks`.
                * "tokens_len" output lengths as number of tokens of shape (B,).
                * "audio": generated waveform of shape (B, T3) (`decode_audio=True`).
                * "audio_len" output lengths as number of waveform samples of shape (B,) (when `decode_audio=True`).
        """
        
        
        input_embeds_system_prompt = self.embed_tokens(sys_prompts)
        # No need this step since encoded_user is all zeros
        #encoded_user = torch.full([len(sys_prompts), 2048], 0.0, device=input_signal.device)
        #input_embeds.add_(encoded_user * self.cfg.get("duplex_user_channel_weight", 1.0))
        if input_signal.shape[1] > 22050 * 200:
            input_signal = input_signal[:, :22050 * 200]
            input_signal_lens = torch.clamp(input_signal_lens, max=22050 * 200)

        input_embeds, lengths = self.perception(
            input_signal=input_signal,
            input_signal_length=input_signal_lens,
        )
        
        input_embeds = torch.cat([input_embeds_system_prompt, input_embeds], dim=1)
        
        B, T_local, H = input_embeds.shape

        # Determine decoding length and pad if FSDP
        if self._use_fsdp:
            T_tensor = torch.tensor([T_local], device=input_embeds.device)
            dist.all_reduce(T_tensor, op=dist.ReduceOp.MAX)
            T = int(T_tensor.item())
            if T > T_local:
                last_frame = input_embeds[:, T_local - 1 : T_local, :]  # (B,1,H)
                pad = last_frame.repeat(1, T - T_local, 1)  # (B, T-T_local, H)
                input_embeds = torch.cat([input_embeds, pad], dim=1)
        else:
            T = T_local

        # Apply channel weight
        input_embeds *= self.cfg.get("duplex_user_channel_weight", 1.0)

        # This cache is for self.llm
        cache = DynamicCache()
        # Call reset_input_and_kv_cache to enable cache for TransformerARSpeechDecoder
        self.speech_generation.reset_input_and_kv_cache(use_cache=True)
        gen_text = torch.empty(B, T, device=self.device, dtype=torch.long)
        gen_audio = torch.empty(B, T, self._num_codebooks, device=self.device, dtype=torch.long)

        # First step, use speech_delay token
        input_embeds[:, 0] += self._get_bos_embedding()
        first_audio = torch.full(
            [B, 1, self._num_codebooks],
            fill_value=self.speech_delay_id,
            device=self.device,
            dtype=torch.long,
        )
        ans = self(input_embeds[:, :1], cache=cache, input_audio_tokens=first_audio, loss_mask=None)
        gen_text[:, 0] = ans["text_logits"][:, -1].argmax(dim=-1)
        gen_audio[:, 0] = ans["audio_logits"][:, -1].argmax(dim=-1)

        # Autoregressive loop
        for t in range(1, T):
            last_emb = self.embed_tokens(gen_text[:, t - 1])
            input_embeds[:, t] += last_emb
            current_audio = gen_audio[:, t - 1 : t, :]
            ans = self(input_embeds[:, t : t + 1], cache=ans["cache"], input_audio_tokens=current_audio)
            gen_text[:, t] = ans["text_logits"][:, -1].argmax(dim=-1)
            gen_audio[:, t] = ans["audio_logits"][:, -1].argmax(dim=-1)
        
        # remove parts corresponding to system prompt
        sys_prompt_batch_len = input_embeds_system_prompt.shape[-2]
        
        gen_text = gen_text[:, sys_prompt_batch_len:]
        gen_audio = gen_audio[:, sys_prompt_batch_len:]
        
        # Trim back to local length if padded
        if self._use_fsdp and T > T_local:
            gen_text = gen_text[:, :T_local]
            gen_audio = gen_audio[:, :T_local]

        ans = {
            "text": tokens_to_str(gen_text, lengths, tokenizer=self.tokenizer, pad_id=self.text_pad_id),
            "tokens_text": gen_text,
            "tokens_audio": gen_audio,
            "tokens_len": lengths,
        }

        if decode_audio:
            gen_audio_codes = replace_control_speech_codes(gen_audio, self._control_codes)
            with fp32_precision(), torch.no_grad():
                predicted_audio, predicted_audio_lens = self.audio_codec.decode(
                    tokens=gen_audio_codes.transpose(1, 2), tokens_len=lengths
                )
            ans["audio"] = predicted_audio
            ans["audio_len"] = predicted_audio_lens

        return ans