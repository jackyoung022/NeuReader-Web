// Separate experimental frontend module. Reuses the pinned official written
// text, Chinese normalizer, make_prompt, MTV loader and x_of_y conversion.
// No call to Generator::generate or Decoder: frontend only, no CPU TTS fallback.
#include <emscripten.h>
#include <minitts/minitts.h>
#include <normaliser/chinese/normalise.h>
#include <normaliser/english/EnglishNormaliser.h>
#include "written_text.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" const char *neutts_data_dir(){ return "/neutts-data"; }
extern "C" const char *neutts_japanese_dir(){ return ""; }
static std::unique_ptr<minitts::Model> model;
static std::unique_ptr<minitts::Generator> converter;
static std::unique_ptr<normaliser::Normaliser> zh, en;
static std::string error_text;
EM_JS(void, emit_prompt, (const char *norm,const char *voice_norm,const int32_t *prefix,int np,const int32_t *text,int nt,int voice_text,int units,int max_frames,double typical_frames), {
  Module.onNeuPrompt?.({normalized:UTF8ToString(norm),voiceNormalized:UTF8ToString(voice_norm),
    prefix:HEAP32.slice(prefix>>>2,(prefix>>>2)+np),text:HEAP32.slice(text>>>2,(text>>>2)+nt),
    voiceText:voice_text,wordCount:units,maxFrames:max_frames,typicalFrames:typical_frames});
});
EM_JS(void, emit_unit, (const char *unit,int spoken), {
  Module.onNeuUnit?.(UTF8ToString(unit),!!spoken);
});
EM_JS(void, emit_voice, (const int32_t *stream,int ns,const float *x,const float *y,int frames,int width), {
  Module.onNeuVoice?.({stream:HEAP32.slice(stream>>>2,(stream>>>2)+ns),
    x:HEAPF32.slice(x>>>2,(x>>>2)+frames*width),y:HEAPF32.slice(y>>>2,(y>>>2)+frames*512),frames,width});
});
EM_JS(void, emit_settings, (double temp,double text,double voice,int ref_gap,int dur_floor,double event_temp,int steps,int cap), {
  Module.onNeuSettings?.({temperature:temp,textGuidance:text,voiceGuidance:voice,refGap:!!ref_gap,durationFloor:dur_floor,eventTemperature:event_temp,flowSteps:steps,maxFrameCap:cap});
});
extern "C" {
EMSCRIPTEN_KEEPALIVE const char *nf_version(){return "2.0.1-frontend-v1";}
EMSCRIPTEN_KEEPALIVE const char *nf_error(){return error_text.c_str();}
EMSCRIPTEN_KEEPALIVE void nf_close(){converter.reset();model.reset();zh.reset();en.reset();}
EMSCRIPTEN_KEEPALIVE int nf_open(){
  error_text.clear();nf_close();
  try{
    model=std::make_unique<minitts::Model>(neurun::GgufFile::from_file("/models/neutts-backbone-q8_0.gguf"));
    if(model->hp.xdim!=96||model->hp.d!=512||model->hp.z_dim!=128)throw std::runtime_error("Unexpected Mini 1 shape");
    converter=std::make_unique<minitts::Generator>(*model,1,1);
    return 0;
  }catch(const std::exception &e){error_text=e.what();nf_close();return 1;}
}
EMSCRIPTEN_KEEPALIVE int nf_prepare(const char *text,const char *language,const char *speaker,const char *transcript){
  error_text.clear();
  try{
    if(!model||!converter||!text||!*text||!transcript||!*transcript||!speaker||!language)throw std::runtime_error("Missing frontend inputs");
    const std::string iso(language),sp(speaker);
    if((iso=="zh"&&(sp!="mei"&&sp!="wei"&&sp!="hao"))||(iso=="en"&&(sp!="amelia"&&sp!="oscar"))||(iso!="zh"&&iso!="en")||model->lang_index(iso)<0)throw std::runtime_error("Unsupported official voice/language");
    if(std::string(text).find("<phoneme")!=std::string::npos)throw std::runtime_error("Typed pronunciations are unsupported");
    auto &normer=iso=="zh"?zh:en;
    if(!normer){
      if(iso=="zh")normer=std::make_unique<normaliser::chinese::ChineseNormaliser>();
      else normer=std::make_unique<normaliser::english::EnglishNormaliser>("en-US");
    }
    const auto norm=minitts::quote_map(normer->Process(neutts_written_text(text,iso),true));
    const auto voice_norm=minitts::quote_map(normer->Process(neutts_written_text(transcript,iso),true));
    const auto units=minitts::whitespace_units(norm), voice_units=minitts::whitespace_units(voice_norm);
    const auto p=minitts::make_prompt(*model,iso,voice_units,norm,units);
    if(p.n_units<=0||p.voice_text<=0||p.max_frames<=0||p.typical_frames>1.5*model->settings.max_frames_cap)throw std::runtime_error("Empty or too long prompt");
    auto v=minitts::load_voice("/voices/"+sp+".mtv");
    if(v.frames<=0||v.frames>128||v.stream.size()>1024)throw std::runtime_error("Unexpected official voice size");
    v.x.resize((size_t)v.frames*model->hp.xdim);
    converter->x_of_y(v.y.data(),v.frames,v.x.data());
    const auto &s=model->settings;
    emit_prompt(norm.c_str(),voice_norm.c_str(),p.prefix.data(),p.prefix.size(),p.text.data(),p.text.size(),p.voice_text,p.n_units,p.max_frames,p.typical_frames);
    for(const auto &u:p.units)emit_unit(u.c_str(),!minitts::is_nonspeech(u));
    emit_voice(v.stream.data(),v.stream.size(),v.x.data(),v.y.data(),v.frames,model->hp.xdim);
    emit_settings(s.temp,s.text,s.voice,s.ref_gap,s.dur_floor,s.event_temp,s.steps,s.max_frames_cap);
    return 0;
  }catch(const std::exception &e){error_text=e.what();return 1;}
}
}
