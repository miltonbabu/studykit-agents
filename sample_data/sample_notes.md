# Database Indexing: B+ Trees and Query Performance

## Why databases use indexes

A database index is an additional data structure that helps the storage engine find rows without scanning the entire table. Without an index, a query that filters on a column may require a full table scan: the database reads every row or table page and tests the condition. A table scan can still be the best choice for a very small table or a query that matches most rows, but it becomes expensive as the table grows.

Indexes trade extra storage and maintenance work for faster lookups. Every index must be updated when rows are inserted, deleted, or when indexed columns change. A table with many indexes therefore performs more work on writes and uses more disk space. Good index design starts from the queries an application actually runs rather than from indexing every column.

Selectivity describes how strongly a condition narrows the result. A unique identifier condition is highly selective because it matches one row. A condition such as "status = active" may match most rows and have low selectivity, so the optimizer might prefer a scan. Database statistics help the query planner estimate these costs.

## The shape of a B+ tree index

A B+ tree is a balanced search tree designed for pages stored on disk. Internal nodes contain routing keys and child pointers, but not the table rows. The routing keys direct a search toward the child page whose key range contains the requested value. Leaf nodes contain index keys together with row identifiers or, in a clustered index, the rows themselves.

All leaves of a B+ tree are at the same depth. This is what "balanced" means: every root-to-leaf path has the same number of levels. A node with high fanout holds many keys and points to many children, so the tree stays shallow even for millions of rows. For an uncached point lookup, the tree height gives the number of index pages read along the root-to-leaf path.

Leaf pages are linked in sorted key order. A range query can search for the first matching leaf and then follow sibling pointers through the remaining leaves without repeatedly returning to the root. This combination of direct point lookups and efficient ordered scans makes the B+ tree a common choice for relational database indexes.

## Inserts, deletes, and rebalancing

Index pages have limited space. When an insertion fills a leaf or internal node beyond its capacity, the node splits into two nodes and the parent receives another routing key. A split can propagate upward and may eventually create a new root, which increases the tree height by one.

Deleting rows can leave a node too empty. The storage engine may merge that node with a neighbor or redistribute keys between siblings. Rebalancing keeps space usage reasonable and preserves the property that every leaf is at the same depth. These maintenance operations are one reason indexes make writes more expensive: a logical row change may require several index-page changes.

Because fanout is usually high, a B+ tree remains shallow. A root and two or three levels of internal nodes can route a lookup over a very large table. The exact fanout depends on key size, page size, and the amount of free space a database reserves in each page.

## Lookup patterns and ordered keys

An equality lookup follows routing keys from the root until it reaches the leaf containing the key. Once the row locator is found, the database can fetch the matching table row unless the needed values are already present in the index.

Keys inside a B+ tree are ordered, so the index supports more than equality. It can serve range conditions such as score >= 80, ordered retrieval, minimum and maximum lookups, and prefix conditions. A hash index, by contrast, is designed mainly for equality. Hash buckets scatter nearby values across the structure and do not preserve global key order, so a hash index is not a good choice for ordered range queries.

A composite index contains several columns in a defined order. For an index on (last_name, first_name), entries are ordered first by last_name and then by first_name within equal last names. The leading column is therefore the easiest entry point for an ordered lookup. A query that filters only on first_name generally cannot use this B+ tree as a direct ordered search path because first_name values are interleaved across many last_name groups. This is often called the leftmost-prefix rule.

## Clustered, secondary, and covering indexes

A clustered index determines the physical or primary storage order of the table rows. Its leaf level contains the rows, so related values appear together and a range scan can read contiguous pages efficiently. A table can have at most one clustered storage order, although some database products use a different name or store the table as a heap.

A secondary index is separate from the main table order. Its leaves contain the indexed key and a row locator that points back to the row. Looking up many rows through a secondary index may require extra page reads because the matching rows are not necessarily adjacent in storage.

A covering index contains every column a query needs. When all referenced columns are present in the index, the database can answer the query from the index alone and avoid fetching the full table row. A covering index can noticeably reduce reads for a frequent query, but duplicating many columns makes the index larger and increases write cost. Covering is therefore a targeted optimization, not a reason to copy every column into every index.

## How the query planner chooses an index

The query planner compares access paths using statistics such as row counts, distinct values, and value distribution. An index is attractive when the condition is selective because few matching rows have to be fetched. If a predicate matches a large fraction of the table, reading the index and then visiting most table rows can cost more than one sequential table scan.

The optimizer also considers ordering and grouping. An index may avoid a separate sort when its key order matches an ORDER BY clause or when a range scan can satisfy the condition directly. Join columns are important as well: an index on the inner side of a join can turn a repeated scan into repeated point lookups.

Some expressions prevent an ordinary B+ tree from being used as a direct lookup. For example, applying an arbitrary function to the indexed column changes the value being compared and may hide the index ordering unless the database supports a matching expression index. The exact behavior varies by database, so the reliable check is the execution plan. Tools such as EXPLAIN show whether the planner uses an index, scans the table, or performs an index-only scan.

## Designing a small useful index set

Start by listing the most important queries, including their filters, joins, ordering, and selected columns. Prefer an index whose leading columns match selective conditions in those queries. Add later columns to support ordering or to cover a small set of frequently requested values. Keep the index key reasonably narrow so more keys fit on each page and fanout remains high.

Avoid adding overlapping indexes without a reason. An index on (customer_id) and another on (customer_id, order_date) may both be useful, but the second can often serve lookups that use only customer_id, so the first may be redundant. Also remember that an index does not help a query if the result needs most of the table anyway. Measure representative workloads and review execution plans before and after a change.

In summary, a B+ tree is valuable because it stays balanced, keeps leaves in sorted order, and supports both point lookups and range scans. A good physical design chooses a small set of indexes that match real access patterns, controls write overhead, and uses clustered, composite, and covering features only where they solve a concrete query problem.
