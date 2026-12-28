"""Selection freshness and export-dialog behavior in a small offline DOM harness."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "sorta/web/app/app.js").read_text(encoding="utf-8")


class TestExchangeChrome(unittest.TestCase):
    def test_export_captions_are_translated(self):
        tree = ast.parse((ROOT / "sorta/ui/strings.py").read_text(encoding="utf-8"))
        found = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args or not isinstance(node.args[0], ast.Dict):
                continue
            keys = node.args[0].keys
            if not any(isinstance(k, ast.Constant) and str(k.value).startswith("exchange_") for k in keys):
                continue
            found.update(ast.literal_eval(node.args[0]))
        used = set(__import__("re").findall(r"I18N\.(exchange_\w+)", SCRIPT))
        self.assertTrue(used)
        for key in used:
            self.assertIn(key, found)
            self.assertEqual(set(found[key]), {"en", "ru", "ja"})
            self.assertTrue(all(found[key].values()))

    def test_dialog_has_explicit_collection_output_and_status_controls(self):
        page = (ROOT / "sorta/web/page.html").read_text(encoding="utf-8")
        for name in ("collection", "title", "output", "browse", "start", "cancel", "close", "progress", "status"):
            self.assertIn(f'id="exchange-{name}"', page)
        self.assertIn('aria-live="polite"', page)

    def test_summary_cards_do_not_become_export_selections(self):
        for name, end in (("renderClusterCard", "function loadClusters"), ("renderEventCard", "function loadEvents")):
            body = SCRIPT.split("function " + name, 1)[1].split(end, 1)[0]
            self.assertNotIn("openExchangeDialog", body)
            self.assertNotIn("exchangeRows", body)


@unittest.skipUnless(shutil.which("node"), "Node is needed for the DOM behavior checks")
class TestExchangeBrowserBehavior(unittest.TestCase):
    def run_node(self, body):
        source = SCRIPT.split("  function makeSelection(gridId) {", 1)[1]
        source = "function makeSelection(gridId) {" + source.split("  // The row itself.", 1)[0]
        program = r'''
const vm = require("vm"), assert = require("assert");
class Element {
  constructor(tag="div") {this.tag=tag;this.children=[];this.options=[];this.events={};this.style={};this.value="";this.selectedIndex=0;this.disabled=false;}
  appendChild(child) {this.children.push(child);if(this.tag==="select")this.options.push(child);return child;}
  setAttribute(k,v) {this[k]=v;}
  addEventListener(k,v) {this.events[k]=v;}
  focus() {}
  trigger(k) {if(this.events[k])return this.events[k].call(this,{target:this});}
  set textContent(v) {this.text=v;if(v===""){this.children=[];this.options=[];}}
  get textContent() {return this.text;}
}
const nodes={}, boxes=[], buttons=[], requests=[], pending=[];
for(const id of ["dialog","collection","title","output","browse","start","cancel","close","progress","status","count","profile","quality","quality-section","estimate","issues","issues-list"])nodes["exchange-"+id]=new Element(id==="collection"?"select":"div");
const grid=new Element();grid.parentNode={insertBefore:(b)=>buttons.push(b)};nodes["search-grid"]=grid;
const context={JSON, Object, Math, document:{getElementById:id=>nodes[id],createElement:tag=>new Element(tag),createTextNode:text=>({text}),querySelectorAll:()=>boxes},
 I18N:new Proxy({}, {get:(_,k)=>String(k)}),makeBtn:()=>new Element("button"),registerBusyRefresh:fn=>fn(),
 updateBusyControlsDisabled:()=>{},fmt:(text,values)=>text+JSON.stringify(values),
 setTimeout:()=>1,clearTimeout:()=>{},browseIntoField:(button,apply)=>apply("C:\\Synthetic"),
 fetch:url=>new Promise(resolve=>pending.push({url,resolve})),
 postJson:(url,data)=>{requests.push({url,data:JSON.parse(JSON.stringify(data))});return Promise.resolve({ok:true,job_id:"synthetic-job"});}};
context.uiBusy=()=>!!context.exchangeRunning;
vm.createContext(context);
vm.runInContext(SOURCE,context);
async function flush(){await new Promise(resolve=>setImmediate(resolve));}
(async()=>{BODY})().catch(error=>{console.error(error);process.exit(1);});
'''.replace("SOURCE", json.dumps(source)).replace("BODY", body)
        result = subprocess.run([shutil.which("node"), "-e", program], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tick_keeps_displayed_token_across_paging_and_rerender(self):
        self.run_node(r'''
const selection=context.makeSelection("search-grid");
const old={index_generation:"generation",row_incarnation:"first",row_version:1};
const label=selection.tick(17,null,null,old),box=label.children[0];boxes.push(box);
old.row_version=99;box.checked=true;box.trigger("change");
assert.equal(selection.exchangeRows()[0].token.row_version,1);
const rerender=selection.tick(17,null,null,{...old,row_version:2});
assert.equal(rerender.children[0].checked,true);
assert.equal(selection.exchangeRows()[0].token.row_version,1);
const next=selection.tick(23,null,null,{...old,row_incarnation:"second",row_version:1});
boxes.length=0;boxes.push(next.children[0]);selection.selectShown();
assert.deepEqual(Array.from(selection.exchangeRows(),r=>r.row_id),["17","23"]);
const copy=selection.exchangeRows();copy[0].token.row_version=900;
assert.equal(selection.exchangeRows()[0].token.row_version,1);
selection.clear();assert.equal(selection.count(),0);assert.equal(buttons[0].disabled,true);
''')

    def test_dialog_exports_captured_rows_without_query_or_reticking(self):
        self.run_node(r'''
const rows=[{row_id:"17",token:{index_generation:"g",row_incarnation:"i",row_version:1}}];
context.openExchangeDialog(rows);
rows[0].token.row_version=2;rows.push({row_id:"99",token:{}});
nodes["exchange-title"].value="Synthetic collection";
nodes["exchange-output"].value="C:\\Synthetic\\Selection.zip";
nodes["exchange-start"].trigger("click");
const request=requests.find(r=>r.url==="/api/exchange/export");
assert.equal(request.data.selected.length,1);assert.equal(request.data.selected[0].token.row_version,1);
assert.deepEqual(Object.keys(request.data).sort(),["collection_id","output","profile","quality","selected","title"]);
assert.equal(request.data.profile,"references");
assert.equal(request.data.quality,"balanced");
assert.equal(request.data.collection_id,null);
const oldPoll=pending.find(p=>p.url==="/api/exchange/status");
oldPoll.resolve({json:()=>Promise.resolve({running:false,result:{output:"OLD"}})});
await flush();assert.equal(context.exchangeRunning,true);
assert.equal(nodes["exchange-close"].disabled,true);
nodes["exchange-cancel"].trigger("click");await flush();
assert.ok(requests.some(r=>r.url==="/api/exchange/cancel"));
''')

    def test_portable_dialog_selects_compatible_lineage_and_quality(self):
        self.run_node(r'''
context.openExchangeDialog([{row_id:"17",token:{index_generation:"g",row_incarnation:"i",row_version:1}}]);
pending.find(p=>p.url==="/api/exchange/collections").resolve({json:()=>Promise.resolve({collections:[
  {collection_id:"local",title:"Local",profile:"references"},
  {collection_id:"mobile",title:"Mobile",profile:"previews"}
]})});
await flush();
nodes["exchange-profile"].value="previews";
nodes["exchange-profile"].trigger("change");
assert.equal(nodes["exchange-collection"].options[1].disabled,true);
assert.equal(nodes["exchange-collection"].options[2].disabled,false);
nodes["exchange-quality"].value="high";
nodes["exchange-quality"].trigger("change");
assert.ok(nodes["exchange-estimate"].textContent.includes("exchange_estimate"));
nodes["exchange-collection"].value="mobile";
nodes["exchange-title"].value="Mobile";
nodes["exchange-output"].value="C:\\Synthetic\\Portable.zip";
nodes["exchange-start"].trigger("click");
assert.equal(requests[0].data.profile,"previews");
assert.equal(requests[0].data.quality,"high");
assert.equal(requests[0].data.collection_id,"mobile");
''')


if __name__ == "__main__":
    unittest.main()
