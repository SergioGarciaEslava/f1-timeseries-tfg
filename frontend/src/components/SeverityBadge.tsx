import React from 'react';

interface SeverityBadgeProps {
  severity: string;
}

export const SeverityBadge: React.FC<SeverityBadgeProps> = ({ severity }) => {
  const norm = severity?.toLowerCase() || 'normal';

  let color = 'var(--severity-normal)';
  let bg = 'var(--severity-normal-soft)';
  let border = 'var(--severity-normal-border)';
  if (norm === 'high') {
    color = 'var(--severity-high)';
    bg = 'var(--severity-high-soft)';
    border = 'var(--severity-high-border)';
  } else if (norm === 'warning') {
    color = 'var(--severity-warning)';
    bg = 'var(--severity-warning-soft)';
    border = 'var(--severity-warning-border)';
  }

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        padding: '2px 8px',
        borderRadius: '12px',
        fontSize: '11px',
        fontWeight: 600,
        letterSpacing: '0.04em',
        textTransform: 'uppercase',
        color: color,
        backgroundColor: bg,
        border: `1px solid ${border}`,
      }}
    >
      {norm}
    </span>
  );
};
