import { test, expect } from '@playwright/test';

test('research, source inspection, comparison, and unsupported query', async ({page}) => {
  await page.goto('/');
  await expect(page.getByRole('heading',{name:/Ancient texts/})).toBeVisible();
  await page.getByLabel('Research query').fill('citta');
  await page.getByRole('button',{name:'Explore texts'}).click();
  await expect(page.getByText('10 passages to explore')).toBeVisible();
  await page.getByRole('button',{name:'Compare passage'}).nth(0).click();
  await page.getByRole('button',{name:'Compare passage'}).nth(0).click();
  await page.getByRole('link',{name:'Compare 2 passages'}).click();
  await expect(page.getByRole('heading',{name:'Read across passages.'})).toBeVisible();
  await page.getByRole('link',{name:'Inspect source'}).first().click();
  await expect(page.getByRole('heading',{name:'Follow the source.'})).toBeVisible();
  await page.getByRole('button',{name:'Mark as read'}).click();
  await expect(page.getByText('Saved to local reading progress.')).toBeVisible();
  await page.goto('/');
  await page.getByLabel('Research query').fill('zxqnonexistenttoken');
  await page.getByRole('button',{name:'Explore texts'}).click();
  await expect(page.getByRole('heading',{name:'No source matches'})).toBeVisible();
  await expect(page.getByRole('status')).toContainText('not provide enough verified evidence');
});

test('challenge completion', async ({page}) => {
  await page.goto('/learn');
  await page.getByLabel('YS, 1.2.1',{exact:true}).check();
  await page.getByRole('button',{name:'Check reference'}).click();
  await expect(page.getByText('That reference matches.')).toBeVisible();
  await expect(page.getByText('1 challenges attempted',{exact:false})).toBeVisible();
});

test('document review, matching and deletion', async ({page}) => {
  await page.goto('/documents');
  await page.getByLabel('Sanskrit or transliterated text').fill('yogaś cittavṛttinirodhaḥ');
  await page.getByRole('button',{name:'Review text'}).click();
  await expect(page.getByRole('heading',{name:'Review the extracted text'})).toBeVisible();
  await page.getByRole('button',{name:'Find source matches'}).click();
  await expect(page.getByText('YS, 1.2.1',{exact:true}).first()).toBeVisible();
  await page.getByRole('button',{name:'Delete temporary document'}).click();
  await expect(page.getByText('Temporary document data deleted from local application storage.')).toBeVisible();
});

test('mobile layout and navigation', async ({page}) => {
  await page.setViewportSize({width:390,height:844});
  await page.goto('/');
  await page.getByRole('button',{name:'Toggle navigation'}).click();
  await page.getByRole('link',{name:'Research Lab',exact:true}).click();
  await expect(page.getByRole('heading',{name:/Measure the method/})).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({path:'../../research/screenshots/mobile-lab.png',fullPage:true});
});

test('desktop visual capture', async ({page}) => {
  await page.setViewportSize({width:1440,height:1100});
  await page.goto('/');
  await expect(page.getByText(/186 source records/)).toBeVisible();
  await page.screenshot({path:'../../research/screenshots/research-desktop.png',fullPage:true});
});

test('PDF upload preserves page review and supports deletion', async ({page}) => {
  await page.goto('/documents');
  await page.getByLabel('Choose PDF').setInputFiles('../../data/samples/text-fixture.pdf');
  await page.getByRole('button',{name:'Extract & review'}).click();
  await expect(page.getByLabel('Source page')).toHaveValue('0');
  await expect(page.getByLabel('Correct the search excerpt (up to 4,000 characters)')).toHaveValue(/citta/);
  await page.getByRole('button',{name:'Find source matches'}).click();
  await expect(page.getByRole('heading',{name:'Candidate source matches'})).toBeVisible();
  await page.getByRole('button',{name:'Delete temporary document'}).click();
  await expect(page.getByText('Temporary document data deleted from local application storage.')).toBeVisible();
});
