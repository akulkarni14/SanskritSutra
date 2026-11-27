import {useState} from 'react';
import {post} from '../lib/api';

export default function OllamaExplanation(){
  const [query,setQuery]=useState('');
  const [result,setResult]=useState<{status:string;interpretation?:string;warning:string}>();
  const [busy,setBusy]=useState(false);
  async function explain(){if(!query.trim())return;setBusy(true);try{setResult(await post('/research/answer',{query,collection:'itihasa',method:'hybrid',limit:5}));}catch(e){setResult({status:'error',warning:(e as Error).message});}finally{setBusy(false);}}
  return <section className="page"><header className="page-heading"><span className="eyebrow">OPTIONAL LOCAL EXPLANATION</span><h1>Read retrieved evidence with Ollama.</h1><p>Ask your local Mistral/Ollama model for a tentative explanation. It receives only retrieved Itihasa passages and its citation identifiers are checked.</p></header><section className="panel ollama-panel"><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Ask about a retrieved passage…"/><button className="button primary" disabled={busy||!query.trim()} onClick={explain}>{busy?'Reading…':'Explain with Ollama'}</button>{result&&<div className="ollama-result"><h2>{result.status==='generated'?'Tentative interpretation':result.status}</h2>{result.interpretation&&<p>{result.interpretation}</p>}<p className="muted">{result.warning}</p></div>}</section></section>;
}
