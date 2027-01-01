export function initials(name: string): string {
  return name.replace(/[^\p{L}\p{N}]/gu, "").slice(0, 2).toUpperCase() || "··";
}

/** What the chat needs to draw a user: a label and a colour, or nothing. */
export interface UserIdentity {
  name: string;
  hue: number;
}

/** The person's avatar: their initials on their colour when we know who they
 *  are, otherwise a neutral glyph (drawn in CSS). */
export function UserAvatar(props: { identity: UserIdentity | null }) {
  if (!props.identity) return <div className="chat-avatar chat-avatar--user" />;
  return (
    <div
      className="chat-avatar chat-avatar--person"
      style={{ background: `hsl(${props.identity.hue} 62% 52%)` }}
      title={props.identity.name}
    >
      {initials(props.identity.name)}
    </div>
  );
}
