// Experimental Emscripten bridge to the official NeuTTS Mini 1 C ABI.
// Compiling this bridge is not sufficient: upstream runtime and every
// dependency must also be ported to wasm32.
#include <emscripten.h>
#include <neutts.h>
#include <string>

static neutts_model *model = nullptr;
static neutts_voice *voice = nullptr;
static std::string voice_key, error_text;
EM_JS(void, emit_audio, (const float *pcm, size_t n), {
  Module.onNeuAudio?.(HEAPF32.slice(pcm >>> 2, (pcm >>> 2) + n));
});
EM_JS(void, emit_word, (const char *word, double start, double end), {
  Module.onNeuWord?.(UTF8ToString(word), start, end);
});
static int audio_cb(const float *pcm, size_t n, void *) { emit_audio(pcm,n); return 1; }
static void word_cb(int, const char *word, double start, double end, void *) { emit_word(word,start,end); }
static int fail(const char *fallback) {
  const char *message = neutts_last_error();
  error_text = message && *message ? message : fallback;
  return 1;
}
extern "C" {
EMSCRIPTEN_KEEPALIVE const char *nr_version() { return neutts_version(); }
EMSCRIPTEN_KEEPALIVE const char *nr_error() { return error_text.c_str(); }
EMSCRIPTEN_KEEPALIVE void nr_close() {
  if (voice) neutts_voice_close(voice);
  if (model) neutts_model_close(model);
  model=nullptr;voice=nullptr;voice_key.clear();
}
EMSCRIPTEN_KEEPALIVE int nr_open(int threads) {
  nr_close();error_text.clear();
  auto options=neutts_options_default();
  options.data_dir="/neutts-data";
  options.n_threads=threads;
  options.neural_engine=NEUTTS_NEURAL_ENGINE_OFF;
  options.telemetry=0;
  if (neutts_model_open("/models/neutts-backbone-q8_0.gguf","/models/neutts-decoder-q8_0.gguf",&options,&model)!=NEUTTS_OK)
    return fail("model open failed");
  return 0;
}
EMSCRIPTEN_KEEPALIVE int nr_synth(const char *text,const char *lang,const char *speaker,const char *transcript) {
  error_text.clear();
  if (!model || !neutts_supports_language(model,lang)) {error_text="model or language unavailable";return 1;}
  const std::string key=std::string(lang)+":"+speaker;
  if (key!=voice_key || !voice) {
    if (voice) neutts_voice_close(voice);
    voice=nullptr;voice_key.clear();
    const std::string path=std::string("/voices/")+speaker+".mtv";
    if(neutts_voice_open(model,path.c_str(),transcript,lang,&voice)!=NEUTTS_OK)return fail("voice open failed");
    voice_key=key;
  }
  neutts_audio *result=nullptr;
  auto status=neutts_synthesize_stream_words(model,voice,text,lang,0,audio_cb,word_cb,nullptr,&result);
  const bool cut=result && neutts_audio_cut_short(result);
  if(result)neutts_audio_free(result);
  if(status!=NEUTTS_OK)return fail("synthesis failed");
  if(cut){error_text="speech exceeded the model duration limit";return 1;}
  return 0;
}
}
