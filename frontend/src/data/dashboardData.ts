import { GlobalState, LapIndex, LapDetail } from './types';

const BASE_URL = '/data';

export async function fetchGlobalState(): Promise<GlobalState> {
  const response = await fetch(`${BASE_URL}/global_state.json`);
  if (!response.ok) {
    throw new Error('Failed to fetch global_state.json');
  }
  return response.json();
}

export async function fetchLapsIndex(): Promise<LapIndex[]> {
  const response = await fetch(`${BASE_URL}/laps_index.json`);
  if (!response.ok) {
    throw new Error('Failed to fetch laps_index.json');
  }
  return response.json();
}

export async function fetchLapDetail(lapUid: string): Promise<LapDetail> {
  const response = await fetch(`${BASE_URL}/laps/lap_${lapUid}.json`);
  if (!response.ok) {
    throw new Error(`Failed to fetch lap details for ${lapUid}`);
  }
  return response.json();
}
