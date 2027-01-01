import assert from "node:assert/strict";
import test from "node:test";
import {readFileSync} from "node:fs";

const html=readFileSync(new URL("../index.html",import.meta.url),"utf8");
const app=readFileSync(new URL("../src/app.js",import.meta.url),"utf8");
const css=readFileSync(new URL("../styles.css",import.meta.url),"utf8");
const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
const idSet=new Set(ids);
const byId=(markup,id)=>new RegExp(`<[^>]+\\bid="${id}"[^>]*>`).exec(markup)?.[0];
const [reader,settings]=html.split('<dialog id="settings-dialog"');
const splitSettings=settings.split("</dialog>")[0];

test("reader redesign retains every runtime DOM hook without duplicate IDs",()=>{
  assert.equal(ids.length,idSet.size);
  for(const [,id] of app.matchAll(/\$\("([^"]+)"\)/g))assert.ok(idSet.has(id),`Missing DOM hook: ${id}`);
});

test("technical configuration, diagnostics and export stay in the settings dialog",()=>{
  for(const id of ["device","voice","language","rate","pause-profile","streaming","sleep","model-license","download-model","import-model","cancel-preparation","benchmark","gpu-probe","clear-model","clear-cache","export-chapter","backup-progress","restore-progress","find-text","extract-chapter","install-app","font-smaller","theme-btn"]){
    assert.ok(byId(splitSettings,id),`Settings control missing: ${id}`);
    assert.equal(byId(reader,id),undefined,`Settings control leaked onto reading surface: ${id}`);
  }
  assert.ok(byId(reader,"import-btn"));assert.ok(byId(reader,"open-settings"));
  for(const id of ["prev","play","next","progress-bar","percent","remaining","book-list","toc","bookmarks","article"])assert.ok(byId(reader,id));
});

test("one default tab is visible in each tabset and all tab targets exist",()=>{
  for(const [attribute,n] of [["nav",3],["settings",5]]){
    const tabs=[...html.matchAll(new RegExp(`<button[^>]*data-${attribute}-tab="[^"]+"[^>]*>`,"g"))].map(m=>m[0]);
    assert.equal(tabs.length,n);
    assert.equal(tabs.filter(t=>t.includes('aria-selected="true"')).length,1);
    for(const tab of tabs){
      const id=/aria-controls="([^"]+)"/.exec(tab)?.[1],target=byId(html,id);
      assert.ok(target,`Missing tabpanel ${id}`);
      assert.ok(target.includes('role="tabpanel"'));
      assert.equal(/\bhidden\b/.test(target),!tab.includes('aria-selected="true"'));
    }
  }
});

test("contextual actions are initially hidden and responsive layout preserves player and dialog",()=>{
  for(const id of ["stop","read-selection","model-setup","cancel-task","cancel-model","sidebar-backdrop"])assert.match(byId(html,id),/\bhidden\b/);
  assert.match(css,/\.reader-app\.mobile-sidebar-open \.sidebar\{display:block/);
  assert.match(css,/\.reader-app \.settings-dialog\[open\]\{display:flex/);
  assert.match(css,/\.reader-app\.night\s*\{/);
  assert.match(app,/if\(needsModelSetup\(\)\)\{showSettings\("model"\)/);
  assert.match(app,/document\.addEventListener\("selectionchange",syncSelectionAction\)/);
});

test("imported covers stay thumbnail-sized even if new markup meets an old cached stylesheet",()=>{
  assert.match(app,/image\.width=39;image\.height=46;/);
  assert.match(app,/img\.width=41;img\.height=57;/);
  assert.match(css,/\.reader-app \.player-cover img\{[^}]*max-width:100%;max-height:100%/);
});
