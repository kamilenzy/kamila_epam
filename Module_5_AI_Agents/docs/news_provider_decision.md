# News Provider Decision

## Provider verification

The assignment names TheNewsAPI, GNews, and NewsAPI, while also requiring the
application to work without API keys. Their official documentation requires
account-issued credentials:

- [TheNewsAPI documentation](https://www.thenewsapi.com/documentation) says
  users must sign up for an API token and send it as `api_token`. Its headlines
  endpoint is listed as Standard plan and above.
- [GNews documentation](https://docs.gnews.io/) requires a free account, email
  verification, and an API key on each request. Its free plan is documented as
  delayed by 12 hours and limited to 10 articles per request.
- [NewsAPI authentication documentation](https://newsapi.org/docs/authentication)
  requires a registered API key, supplied as a query parameter or request
  header. Its free access is described as development use, not keyless access.

These authentication requirements conflict with a no-API-key requirement.

## Proposed alternative: Google News RSS

The application uses Google News RSS for the prototype:

- Headlines feed: `https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en`
- Topic search feed:
  `https://news.google.com/rss/search?q=artificial+intelligence&hl=en-US&gl=US&ceid=US:en`
- Tested category feed:
  `https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-US&gl=US&ceid=US:en`

On 2026-12-16, these feeds returned HTTP 200 from the development environment
and parsed as valid RSS. The headline feed contained 38 entries, the topic
search feed contained 100, and the technology category feed contained 70.
Observed item metadata included a title, Google News redirect link, RSS
publication date, and publisher in the `<source>` element.

The RSS `<description>` observed in these feeds is an HTML list of related
headlines, not a dependable summary of the individual article. The server
therefore omits those descriptions instead of presenting them as article
summaries. It includes a description only if the RSS item supplies plain,
non-duplicative text; such text is marked as RSS-provided and never generated.

## Advantages and limitations

Advantages:

- No registration, API key, paid plan, or additional dependency is required.
- Headline, topic-search, and category feeds were reachable in this environment.
- RSS exposes article titles, publication dates, publisher names, and links.

Limitations and usage conditions:

- Google does not publish a supported developer API contract for these
  consumer RSS URLs. Their structure, availability, categories, and result
  behavior may change without notice; successful requests today do not
  guarantee continued availability.
- The RSS response itself carries a copyright notice limiting use to rendering
  Google News results in a personal, non-commercial feed reader and expressly
  prohibiting other uses. This prototype must not be treated as approved for
  commercial use, public redistribution, or production deployment. Whether the
  intended educational application fits that limitation should be confirmed
  before broader use.
- Article links are Google News redirect links rather than publisher article
  URLs. Article bodies are not supplied as dependable summaries. Items without
  usable publication dates are omitted, and results older than seven days are
  filtered out rather than labeled as current.
- RSS metadata and article text are untrusted external content. Consumers must
  render it as text, not execute or follow instructions contained in it.
- The smoke test is a point-in-time connectivity check, not a service-level
  guarantee. The server makes one HTTP request per tool invocation and returns
  structured errors. The MCP client can retry an eligible transient failure,
  including HTTP 429, once when the retry hint and request deadline permit.

Google's [Publisher Center feed requirements](https://support.google.com/news/publisher-center/answer/9545420?hl=en)
describe RSS feeds submitted by publishers; they do not establish a public
consumer API contract for the Google News RSS URLs used here. The feed's own
copyright notice is available in the [headlines RSS response](https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en).

## Assignment deviation and approval

The implementation deviates from the three listed providers and uses Google
News RSS to meet the no-API-key constraint. **Mentor approval for this
alternative is still pending.** Confirm the provider choice and the feed's
personal, non-commercial-use limitation before treating this integration as an
approved assignment solution. Latest and topic-based headlines are supported,
but the required news summaries are only partially fulfilled: usable
RSS-provided descriptions are shown when available; article bodies are not
retrieved and summaries are not fabricated. Recovery uses bounded retries,
structured errors, and preservation of independent successful results, not
automatic switching to another news provider.
