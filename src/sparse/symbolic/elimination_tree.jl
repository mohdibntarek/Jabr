# Elimination tree construction and postordering (Liu, 1990).

"""
    etree(A) -> parent

Compute the elimination tree from the stored lower-triangle entries of `A`.
`parent[j]` is the row index of the first off-diagonal nonzero in column `j` of
the Cholesky factor (0 denotes a root). The caller must pass the *symmetric*
structure (e.g. `_symmetricize(A)`); only `i < j` entries are read.
"""
function etree(A::SparseMatrixCSC)
    A = _csc_form(A)
    n = size(A, 2)
    colptr = A.colptr
    rowval = A.rowval

    parent = zeros(Int, n)
    ancestor = zeros(Int, n)

    @inbounds for k in 1:n
        for p in colptr[k]:(colptr[k + 1] - 1)
            i = rowval[p]
            i < k || continue
            inext = i
            while ancestor[inext] != 0
                inext2 = ancestor[inext]
                ancestor[inext] = k
                inext = inext2
            end
            if inext != k
                parent[inext] = k
                ancestor[inext] = k
            end
        end
    end
    return parent
end

function etree_children(parent::Vector{<:Integer})
    n = length(parent)
    children = [Int[] for _ in 1:n]
    @inbounds for c in 1:n
        p = parent[c]
        if p != 0
            push!(children[p], c)
        end
    end
    return children
end

"""
    postorder(parent) -> post

A postordering of the elimination tree: `post` is a permutation of `1:n` with
children appearing before their parents.
"""
function postorder(parent::Vector{<:Integer})
    n = length(parent)
    # Linked child lists (head[node] = first child, nextsib[c] = next sibling)
    # avoid allocating n per-node child vectors. Building in reverse column
    # order preserves the ascending-child traversal of `etree_children`.
    head = zeros(Int, n)
    nextsib = zeros(Int, n)
    @inbounds for c in n:-1:1
        p = parent[c]
        p == 0 && continue
        nextsib[c] = head[p]
        head[p] = c
    end
    post = Vector{Int}(undef, n)
    stack = Int[]
    sizehint!(stack, n)
    for r in n:-1:1
        parent[r] == 0 || continue
        push!(stack, r)
    end
    k = 1
    @inbounds while !isempty(stack)
        node = last(stack)
        c = head[node]
        if c != 0
            head[node] = nextsib[c]
            push!(stack, c)
        else
            pop!(stack)
            post[k] = node
            k += 1
        end
    end
    return post
end
