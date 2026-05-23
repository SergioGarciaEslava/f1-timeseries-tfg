import React from 'react';

interface SeverityBadgeProps {
  severity: string;
}

const SeverityBadgeInner: React.FC<SeverityBadgeProps> = ({ severity }) => {
  const norm = severity?.toLowerCase() || 'normal';

  let color = 'var(--severity-normal)';
  let glow = 'rgba(0, 200, 83, 0.18)';
  if (norm === 'high') {
    color = 'var(--severity-high)';
    glow = 'rgba(255, 24, 1, 0.20)';
  } else if (norm === 'warning') {
    color = 'var(--severity-warning)';
    glow = 'rgba(255, 200, 0, 0.20)';
  }

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        padding: '1px 6px',
        borderRadius: '2px',
        fontSize: '12px',
        fontWeight: 600,
        letterSpacing: '0.06em',
        textTransform: 'uppercase',
        fontFamily: 'var(--font-display)',
        color: color,
        backgroundColor: glow,
        border: `1px solid ${color}`,
      }}
    >
      {norm}
    </span>
  );
};

export const SeverityBadge = React.memo(SeverityBadgeInner);
