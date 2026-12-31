import { useState } from "react";

import type { Card } from "../../api/playerAnalysis";

type CardImageProps = { card: Pick<Card, "name" | "icon_url">; decorative?: boolean };

/** Supercell fan kit art for forms whose official image is listed but not uploaded. */
const FAN_KIT_ART: Record<string, string> = {
  "https://api-assets.clashroyale.com/cardevolutions/300/p7OQmOAFTery7zCzlpDdm-LOD1kINTm42AwIHchZfWk.png":
    "https://media.ffycdn.net/eu/supercell/xz3VSQTeBuz2HNLsFLma.png?width=285",
};

/** Official form art comes first so a late upload takes over; base art shares its filename. */
function imageSources(url: string | null): string[] {
  if (url == null) return [];
  const fanKitUrl = FAN_KIT_ART[url];
  const baseUrl = url.replace(/\/(cardevolutions|cardheroes)\//, "/cards/");
  return [...new Set([url, ...(fanKitUrl ? [fanKitUrl] : []), baseUrl])];
}

function CardImage({ card, decorative = false }: CardImageProps) {
  const [failedUrls, setFailedUrls] = useState<string[]>([]);
  const source = imageSources(card.icon_url).find((url) => !failedUrls.includes(url));
  if (source === undefined) {
    return (
      <span className="card-tile" title={card.name} aria-hidden={decorative || undefined}>
        {card.name}
      </span>
    );
  }
  return (
    <img
      className="card-image"
      src={source}
      alt={decorative ? "" : card.name}
      loading="lazy"
      onError={() => setFailedUrls((urls) => [...urls, source])}
    />
  );
}

export { CardImage };
