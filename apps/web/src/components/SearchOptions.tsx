export type InputScript = 'auto' | 'iast';
export type PassageMode = 'original' | 'chunked' | 'bilingual';
export default function SearchOptions({script, mode, onScript, onMode, semantic = false}: {
  script: InputScript; mode: PassageMode; onScript: (value: InputScript)=>void; onMode: (value: PassageMode)=>void; semantic?: boolean;
}) {
  return <div className="search-options"><label>Input format <select value={script} onChange={e=>onScript(e.target.value as InputScript)}>
    <option value="auto">English / Devanagari (unchanged)</option><option value="iast">IAST Sanskrit → Devanagari</option>
  </select></label><label>Passage handling <select value={mode} onChange={e=>onMode(e.target.value as PassageMode)}>
    {semantic && <option value="bilingual">English concepts · translation-assisted search</option>}
    <option value="chunked">Full passage · overlapping windows</option><option value="original">Original benchmark · first 128 tokens</option>
  </select></label><p className="caption">Choose IAST explicitly for Roman Sanskrit, including forms without diacritics. Window search covers long inputs without discarding their tails. Saved dashboard metrics describe original benchmark mode.{semantic && ' For English conceptual questions, try translation-assisted search: it uses attributed English metadata to find linked Sanskrit, not Sanskrit-only embeddings.'}</p></div>;
}
