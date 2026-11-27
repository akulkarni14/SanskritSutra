import { test, expect } from '@playwright/test';

test('semantic dashboard exports actual results and explains the separate task',async({page,request})=>{
  const report=await (await request.get('http://127.0.0.1:8000/api/option2/semantic')).json();
  await page.goto('/experiments');
  await expect(page.getByRole('heading',{name:'Beyond translation lookup.'})).toBeVisible();
  await expect(page.getByRole('cell',{name:report.test[report.selection.selected].metrics['recall@10'].toFixed(4),exact:true}).first()).toBeVisible();
  await expect(page.getByText(/not independent human validation/)).toBeVisible();
  const pending=page.waitForEvent('download');
  await page.getByRole('button',{name:'Export semantic results'}).click();
  expect((await pending).suggestedFilename()).toBe('semantic-search-experiment.json');
  await page.getByText('Questions and remaining retrieval errors',{exact:true}).click();
  await expect(page.getByRole('heading',{name:/sem-07/})).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  await page.setViewportSize({width:1440,height:1000});
  await page.screenshot({path:'test-results/semantic-dashboard.png',fullPage:true});
  await page.goto('/methodology');
  await expect(page.getByRole('heading',{name:'Conceptual questions: a separate evaluation.'})).toBeVisible();
});

test('English conceptual search uses translation-assisted retrieval',async({page,request})=>{
  await page.goto('/');
  await page.getByLabel('Passage handling').selectOption('bilingual');
  await page.getByLabel('Retrieval query').fill('How can an appetite for possessions keep growing even after a person becomes rich?');
  await page.getByRole('button',{name:'Retrieve passages'}).click();
  await expect(page.getByText(/Translation-assisted search uses attributed/)).toBeVisible({timeout:60000});
  await expect(page.getByRole('link',{name:'Inspect original record'}).first()).toBeVisible();
  const response=await request.post('http://127.0.0.1:8000/api/option2/search',{data:{query:'Why does anger cause harm?',passage_mode:'bilingual'}});
  expect(response.status()).toBe(200);
  const result=await response.json();
  expect(result.processing.passage_mode).toBe('bilingual');
  expect(result.results[0].component_ranks.translation_dense).toBe(1);
});

test('IAST conversion matches Devanagari retrieval and exposes source windows',async({page,request})=>{
  const post=(query:string,input_script:string)=>request.post('http://127.0.0.1:8000/api/option2/search',{data:{query,input_script,passage_mode:'chunked',limit:5}});
  const roman=await post('rāmaḥ','iast');const deva=await post('रामः','auto');
  expect(roman.status()).toBe(200);expect(deva.status()).toBe(200);
  const a=await roman.json(),b=await deva.json();
  expect(a.normalized_query).toBe('रामः');
  expect(a.results.map((r:{id:string})=>r.id)).toEqual(b.results.map((r:{id:string})=>r.id));
  for(const hit of a.results){expect(hit.sanskrit.slice(hit.matched_excerpt.start,hit.matched_excerpt.end)).toBe(hit.matched_excerpt.text);}
  await page.goto('/');await page.getByLabel('Input format').selectOption('iast');
  await page.getByLabel('Retrieval query').fill('rāmaḥ');await page.getByRole('button',{name:'Retrieve passages'}).click();
  await expect(page.getByText(/Search representation:/)).toBeVisible();
  await expect(page.getByText(/Matched window/).first()).toBeVisible();
});

test('optional study metrics and selected-checkpoint retrieval',async({page,request})=>{
  const study=await (await request.get('http://127.0.0.1:8000/api/option2/study')).json();
  expect(study.runs).toHaveLength(9);
  await page.goto('/study');
  await expect(page.getByRole('heading',{name:'More data. Multiple seeds.'})).toBeVisible();
  await expect(page.getByRole('heading',{name:'Study boundaries'})).toBeVisible();
  await page.getByLabel('Study retrieval query').fill('the king and his sons');
  await page.getByRole('button',{name:'Search study checkpoint'}).click();
  await expect(page.getByRole('link',{name:'Inspect original record'}).first()).toBeVisible({timeout:60000});
});

test('assignment homepage and real retrieval', async({page})=>{
  await page.goto('/');
  await expect(page.getByRole('heading',{name:/Across languages/})).toBeVisible();
  await page.getByLabel('Retrieval query').fill('the king and his sons');
  await page.getByRole('button',{name:'Retrieve passages'}).click();
  await expect(page.getByRole('link',{name:/Inspect original record/}).first()).toBeVisible({timeout:60000});
  await expect(page.getByText(/M. N. Dutt/).first()).toBeVisible();
  await expect(page.getByRole('link',{name:'Learn',exact:true})).toHaveCount(0);
});
test('experiment and dataset use saved API data', async({page,request})=>{
  const summary=await (await request.get('http://127.0.0.1:8000/api/option2/summary')).json();
  expect(summary.training_mode).toBe('last_transformer_block');
  expect(summary.candidate_count).toBeGreaterThan(summary.evaluated_queries);
  await page.goto('/experiments');
  await expect(page.getByRole('heading',{name:'Measure the change.'})).toBeVisible();
  await expect(page.getByRole('cell',{name:summary.results.trained_dense['recall@10'].toFixed(4),exact:true}).first()).toBeVisible();
  const download=page.waitForEvent('download');
  await page.getByRole('button',{name:'Export experiment'}).click();
  expect((await download).suggestedFilename()).toBe('option2-experiment.json');
  await page.getByRole('link',{name:'Dataset',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Itihāsa',exact:true})).toBeVisible();
  await page.getByText('Inspect split checksums').click();
  await expect(page.locator('.checksum').first()).toBeVisible();
});
test('mobile layout and navigation',async({page})=>{
  await page.setViewportSize({width:390,height:844}); await page.goto('/');
  await expect(page.getByRole('heading',{name:/Across languages/})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  await page.getByRole('button',{name:'Toggle navigation'}).click();
  await page.getByRole('link',{name:'Methodology',exact:true}).click();
  await expect(page.getByRole('heading',{name:'The method, without the mystery.'})).toBeVisible();
  await page.screenshot({path:'test-results/assignment-mobile.png',fullPage:true});
});
test('desktop capture and unknown route', async({page})=>{
  await page.setViewportSize({width:1440,height:1000}); await page.goto('/');
  await expect(page.getByRole('heading',{name:/Across languages/})).toBeVisible();
  await page.screenshot({path:'test-results/assignment-desktop.png',fullPage:true});
  await page.goto('/unknown-route'); await expect(page.getByRole('heading',{name:'This page is not in the experiment.'})).toBeVisible();
});

test('theme switch provides a readable dark research view', async({page})=>{
  await page.setViewportSize({width:1440,height:1000}); await page.goto('/');
  const toggle=page.getByRole('button',{name:'Switch to dark mode'});
  await expect(toggle).toBeVisible(); await toggle.click();
  await expect(page.locator('html')).toHaveAttribute('data-theme','dark');
  await expect(page.getByRole('button',{name:'Switch to light mode'})).toBeVisible();
  await expect(page.getByRole('heading',{name:/Across languages/})).toBeVisible();
  await page.screenshot({path:'test-results/assignment-dark.png',fullPage:true});
});
