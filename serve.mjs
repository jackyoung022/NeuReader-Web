// Dependency-free static dev/production preview. No speech server or uploads.
import http from "node:http";
import {readFile,stat,realpath} from "node:fs/promises";
import path from "node:path";
import {fileURLToPath} from "node:url";
const root=path.dirname(fileURLToPath(import.meta.url)),port=Number(process.env.PORT||4173);
const dist=process.argv.includes("--dist"),base=dist?path.join(root,"dist"):root;
const types={".html":"text/html; charset=utf-8",".js":"text/javascript; charset=utf-8",".mjs":"text/javascript; charset=utf-8",".css":"text/css; charset=utf-8",".json":"application/json; charset=utf-8",".webmanifest":"application/manifest+json",".wasm":"application/wasm",".png":"image/png",".webp":"image/webp",".data":"application/octet-stream",".txt":"text/plain; charset=utf-8",".md":"text/plain; charset=utf-8"};
const server=http.createServer(async(req,res)=>{
  try{
    if(req.method!=="GET"&&req.method!=="HEAD"){res.writeHead(405);return res.end();}
    const url=new URL(req.url,"http://localhost"),name=decodeURIComponent(url.pathname);
    const app=name==="/"||name==="/index.html"||name==="/chrome-smoke.html"||name==="/update.html"||name==="/styles.css"||/^\/src\/[a-z0-9-]+\.js$/.test(name);
    const asset=name==="/art/mist-lake.webp"||name==="/licenses/"||/^\/licenses\/(?:[A-Za-z0-9_-]+\/)*[A-Za-z0-9_.-]+$/.test(name)||/^\/neutts-runtime(?:-mt)?\/licenses\/(?:[A-Za-z0-9_-]+\/)*[A-Za-z0-9_.-]+$/.test(name)||/^\/neutts-frontend\/(manifest\.json|frontend\.(mjs|wasm|data)|licenses\/(?:[A-Za-z0-9_-]+\/)*[A-Za-z0-9_.-]+)$/.test(name)||name==="/manifest.webmanifest"||/^\/icons\/icon-(192|512)\.png$/.test(name)||/^\/neutts-runtime(?:-mt)?\/(manifest\.json|neutts\.(mjs|wasm|data|worker\.(mjs|js)))$/.test(name);
    const sw=dist&&name==="/sw.js";
    if(!app&&!asset&&!sw){res.writeHead(404);return res.end("Not found");}
    const served=asset&&!dist?path.join(base,"public"):base;
    const file=await realpath(path.join(served,name==="/"?"/index.html":name==="/licenses/"?"/licenses/index.html":name));
    if(!file.startsWith(await realpath(served)+path.sep)||!(await stat(file)).isFile())throw Error();
    const data=await readFile(file);
    res.writeHead(200,{"Content-Type":types[path.extname(file)]||"application/octet-stream","Cache-Control":"no-cache","X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","Cross-Origin-Opener-Policy":"same-origin","Cross-Origin-Embedder-Policy":"require-corp","Cross-Origin-Resource-Policy":"same-origin"});
    res.end(req.method==="HEAD"?undefined:data);
  }catch{res.writeHead(404);res.end("Not found");}
});
server.on("error",error=>{console.error("Static server failed:",error.message);process.exitCode=1;});
server.listen(port,"127.0.0.1",()=>console.log("NeuReader Web · http://localhost:"+server.address().port+" ("+(dist?"PWA production preview":"development")+")"));
