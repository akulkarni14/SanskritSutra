import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, test, vi } from 'vitest';
import { OptionTwo } from '../src/components/OptionTwo';

afterEach(() => vi.unstubAllGlobals());
test('assignment renders actual API metrics and attributed search evidence', async () => {
  const fetch = vi.fn(async (url: string) => ({ok: true, json: async () => url.endsWith('/summary') ?
    {status: 'trained', training: 'test training configuration', results: {trained_dense: {'recall@5': .25, 'recall@10': .5, 'mrr@10': .2, 'ndcg@10': .3}}, limitations: ['Fixture benchmark']} :
    {warning: 'Unverified candidates', results: [{id: 'fixture', sanskrit: 'योग', english: 'Fixture translation', source_url: 'https://example.org/source', score: .7}]}}));
  vi.stubGlobal('fetch', fetch);
  render(<OptionTwo/>);
  expect(await screen.findByText('0.500')).toBeInTheDocument();
  const user = userEvent.setup();
  await user.type(screen.getByLabelText('Search the trained Itihāsa demo'), 'test query');
  await user.click(screen.getByRole('button', {name: 'Search trained model'}));
  expect(await screen.findByText('Unverified candidates')).toBeInTheDocument();
  expect(screen.getByText(/M. N. Dutt/)).toBeInTheDocument();
  expect(screen.getByRole('link', {name: 'Inspect source: fixture'})).toHaveAttribute('href', 'https://example.org/source');
});

test('assignment has an honest missing-checkpoint state', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => ({ok: true, json: async () => ({status: 'not_trained'})})));
  render(<OptionTwo/>);
  expect(await screen.findByText(/No saved training run yet/)).toBeInTheDocument();
  expect(screen.queryByRole('button', {name: 'Search trained model'})).not.toBeInTheDocument();
});

test('explanation shows validated citations and uncertainty', async () => {
  const evidence = {warning: 'Candidate evidence', results: [{id: 'p1', sanskrit: 'योग', english: 'Fixture translation', source_url: 'https://example.org/p1', score: .5}]};
  vi.stubGlobal('fetch', vi.fn(async (url: string) => ({ok: true, json: async () =>
    url.endsWith('/summary') ? {status: 'trained', results: {}} :
    url.endsWith('/answer') ? {status: 'generated', interpretation: 'Tentative explanation', citations: ['p1'], warning: 'AI interpretation, not verified.', evidence} : evidence})));
  render(<OptionTwo/>);
  const user = userEvent.setup();
  await user.type(await screen.findByLabelText('Search the trained Itihāsa demo'), 'king brothers');
  await user.click(screen.getByRole('button', {name: 'Search trained model'}));
  await user.click(await screen.findByRole('button', {name: 'Explain retrieved evidence'}));
  expect(await screen.findByText('Tentative explanation')).toBeInTheDocument();
  expect(screen.getByText('AI interpretation, not verified.')).toBeInTheDocument();
  expect(screen.getByRole('link', {name: 'p1'})).toHaveAttribute('href', 'https://example.org/p1');
});
