export function formatNumber(val: number | null | undefined, decimals = 3): string {
  if (val === null || val === undefined || isNaN(val)) return '-';
  return val.toFixed(decimals);
}

export function formatSigned(val: number | null | undefined, decimals = 3): string {
  if (val === null || val === undefined || isNaN(val)) return '-';
  return val > 0 ? `+${val.toFixed(decimals)}` : val.toFixed(decimals);
}

export function formatPercent(val: number | null | undefined, decimals = 1): string {
  if (val === null || val === undefined || isNaN(val)) return '-';
  // Assumes val is a ratio (e.g. 0.05 for 5%)
  return `${(val * 100).toFixed(decimals)}%`;
}
